"""Export a blind, balanced sample of dev claims for hand labelling, and score the judge on the labels.

Sample: 200 claims, equal share per system (model), stratified by question type,
seeded. The annotator sees question, claim and snippets only (no system, no judge output).
"""
from __future__ import annotations

import csv
import json
import random

from .claims import split_claims
from .data_load import ROOT, load_config, load_split
from .pipeline import claim_id
from .score_runs import load_run

ANN = ROOT / "annotation"


def dev_claims(runs: list[str]) -> list[dict]:
    qs = {q["id"]: q for q in load_split("dev")}
    out = []
    for run in runs:
        for r in load_run(run):
            for c in split_claims(r["ideal_answer"]):
                out.append({"claim_id": claim_id(r["qid"], c, r["snippets_used"]), "run": run, "qid": r["qid"], "type": r["type"],
                            "question": qs[r["qid"]]["question"], "claim": c, "snippets": r["snippets_used"]})
    return out


def export(runs: list[str], n: int = 200) -> None:
    cfg = load_config()
    rng = random.Random(cfg["seed"])
    claims, seen = [], set()
    for c in dev_claims(runs):  # identical claim+evidence from two systems counts once
        if c["claim_id"] not in seen:
            seen.add(c["claim_id"])
            claims.append(c)
    sample = []
    for ri, run in enumerate(runs):
        pool = [c for c in claims if c["run"] == run]
        by_type = {t: [c for c in pool if c["type"] == t] for t in ["yesno", "factoid", "list", "summary"]}
        take = n // len(runs) + (1 if ri < n % len(runs) else 0)
        chosen = []
        for i, t in enumerate(by_type):
            k = take // 4 + (1 if i < take % 4 else 0)
            chosen += rng.sample(by_type[t], min(k, len(by_type[t])))
        sample += chosen
    rng.shuffle(sample)
    ANN.mkdir(exist_ok=True)
    (ANN / "sample_meta.jsonl").write_text("\n".join(json.dumps(
        {k: c[k] for k in ("claim_id", "run", "qid", "type")}) for c in sample) + "\n")
    with open(ANN / "claims_to_label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "claim_id", "question", "claim", "snippets", "label", "note"])
        for i, c in enumerate(sample, 1):
            w.writerow([i, c["claim_id"], c["question"], c["claim"], "\n\n".join(f"- {s}" for s in c["snippets"]), "", ""])
    print(f"wrote {len(sample)} claims to annotation/claims_to_label.csv")


if __name__ == "__main__":
    import sys
    export(sys.argv[1:])
