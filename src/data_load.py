"""Load BioASQ Task B and PubMedQA, and build fixed splits.

BioASQ split (time split): the test set is every question present in the newest
training release (15b) but absent from an older release (13b), i.e. questions added
for BioASQ 14 and 15. The dev set is a seeded, type-stratified sample of the older
questions. Only question ids are written to `splits/`; the data itself stays in data/.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["yesno", "factoid", "list", "summary"]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _dedupe(texts: list[str]) -> list[str]:
    seen, out = set(), []
    for t in texts:
        key = " ".join(t.split()).lower()
        if key and key not in seen:
            seen.add(key)
            out.append(" ".join(t.split()))
    return out


def _first_ideal(ideal) -> str:
    return ideal[0] if isinstance(ideal, list) else ideal


def normalise_bioasq(q: dict) -> dict:
    """Return one question in the project's common format."""
    return {
        "id": q["id"],
        "source": "bioasq",
        "type": q["type"],
        "question": q["body"].strip(),
        "snippets": _dedupe([s["text"] for s in q.get("snippets", [])]),
        "ideal_answers": q["ideal_answer"] if isinstance(q["ideal_answer"], list) else [q["ideal_answer"]],
        "exact_answer": q.get("exact_answer"),
    }


def load_bioasq_raw(path: str | Path) -> list[dict]:
    with open(ROOT / path) as f:
        return json.load(f)["questions"]


def make_bioasq_splits(cfg: dict) -> dict[str, list[str]]:
    new = load_bioasq_raw(cfg["data"]["bioasq_path"])
    old_ids = {q["id"] for q in load_bioasq_raw(cfg["data"]["bioasq_old_path"])}
    test = sorted(q["id"] for q in new if q["id"] not in old_ids)
    rng = random.Random(cfg["seed"])
    dev = []
    for t in TYPES:
        pool = sorted(q["id"] for q in new if q["id"] in old_ids and q["type"] == t)
        dev += sorted(rng.sample(pool, cfg["splits"]["dev_per_type"]))
    # jtrain: training questions for the distilled open judge (older pool, disjoint from dev and test)
    rng2 = random.Random(cfg["seed"] + 1)
    jtrain = []
    for t in TYPES:
        pool = sorted(q["id"] for q in new if q["id"] in old_ids and q["type"] == t and q["id"] not in set(dev))
        jtrain += sorted(rng2.sample(pool, cfg["splits"]["jtrain_per_type"]))
    return {"dev": dev, "test": test, "jtrain": jtrain}


def load_pubmedqa(cfg: dict) -> list[dict]:
    """PubMedQA pqa_labeled (1,000 expert-labelled questions), cached locally."""
    from datasets import load_dataset

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train",
                      cache_dir=str(ROOT / cfg["data"]["pubmedqa_dir"]))
    out = []
    for r in ds:
        out.append({
            "id": str(r["pubid"]),
            "source": "pubmedqa",
            "type": "yesno",
            "question": r["question"].strip(),
            "snippets": _dedupe(r["context"]["contexts"]),
            "ideal_answers": [r["long_answer"]],
            "exact_answer": r["final_decision"],  # yes / no / maybe
        })
    return out


def make_pubmedqa_split(cfg: dict, items: list[dict]) -> list[str]:
    rng = random.Random(cfg["seed"])
    return sorted(rng.sample(sorted(i["id"] for i in items), cfg["splits"]["pubmedqa_test_n"]))


def build_splits(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    sd = ROOT / cfg["data"]["splits_dir"]
    sd.mkdir(exist_ok=True)
    splits = make_bioasq_splits(cfg)
    # B3 context-length sweep runs on a seeded 50-per-type subset of test (compute limit).
    rng = random.Random(cfg["seed"] + 1)
    raw = {q["id"]: q for q in load_bioasq_raw(cfg["data"]["bioasq_path"])}
    splits["test_b3"] = sorted(i for t in TYPES for i in rng.sample(
        [x for x in splits["test"] if raw[x]["type"] == t], cfg["splits"]["b3_per_type"]))
    splits["pubmedqa_test"] = make_pubmedqa_split(cfg, load_pubmedqa(cfg))
    for name, ids in splits.items():
        (sd / f"{name}.txt").write_text("\n".join(ids) + "\n")


def load_split(name: str, cfg: dict | None = None) -> list[dict]:
    """Load the questions of one split: dev, test or pubmedqa_test."""
    cfg = cfg or load_config()
    ids = (ROOT / cfg["data"]["splits_dir"] / f"{name}.txt").read_text().split()
    if name.startswith("pubmedqa"):
        pool = {q["id"]: q for q in load_pubmedqa(cfg)}
    else:
        pool = {q["id"]: normalise_bioasq(q) for q in load_bioasq_raw(cfg["data"]["bioasq_path"])}
    return [pool[i] for i in ids]


def split_table(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    table = {}
    for name in ["dev", "test", "test_b3", "pubmedqa_test"]:
        qs = load_split(name, cfg)
        c = Counter(q["type"] for q in qs)
        table[name] = {
            "n": len(qs),
            "by_type": {t: c.get(t, 0) for t in TYPES},
            "mean_snippets": round(sum(len(q["snippets"]) for q in qs) / len(qs), 2),
            "mean_snippet_words": round(sum(len(" ".join(q["snippets"]).split()) for q in qs) / len(qs), 1),
        }
        if name == "pubmedqa_test":
            table[name]["labels"] = dict(Counter(q["exact_answer"] for q in qs))
    return table


if __name__ == "__main__":
    cfg = load_config()
    build_splits(cfg)
    t = split_table(cfg)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "splits.json").write_text(json.dumps(t, indent=2))
    print(json.dumps(t, indent=2))
