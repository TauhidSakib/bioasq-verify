"""M1 verify-and-drop and M2 verify-and-rewrite, plus support-rate scoring.

Two judges are kept apart on purpose:
- FILTER judge: used inside M1/M2 to decide what to drop or rewrite.
- EVAL judge: a different LLM for the quote step; used only to measure support.
Measuring M1 with its own filter judge would give ~100% by construction.
"""
from __future__ import annotations

import json
import re

from .claims import join_claims, split_claims
from .data_load import ROOT, load_config, load_split
from .generate import load_cache, ollama
from .verify import decide, judge_claims

FALLBACK = "The provided evidence does not answer this question."
_DECISION = re.compile(r"^\s*(yes|no)\b", re.I)


def claim_id(qid: str, claim: str, snippets: list[str]) -> str:
    """Cache key independent of the system, so identical claims are judged once."""
    return f"{qid}|{hash_text(claim)}|{hash_text(chr(10).join(snippets))}"


def claim_items(rec: dict, tag: str = "") -> list[dict]:
    return [{"claim_id": claim_id(rec["qid"], c, rec["snippets_used"]), "claim": c, "snippets": rec["snippets_used"]}
            for c in split_claims(rec["ideal_answer"])]


def hash_text(s: str) -> str:
    import hashlib
    return hashlib.md5(s.encode()).hexdigest()[:10]


def _with_decision(original: str, body: str) -> str:
    m = _DECISION.match(original)
    if m and body != FALLBACK:
        return f"{m.group(1).capitalize()}. {body}"
    return body


def m1_drop(recs: list[dict], tag: str, judge: dict) -> list[dict]:
    cfg = load_config()
    out = []
    for r in recs:
        items = claim_items(r, tag)
        js = judge_claims(items, cfg, judge["cache"], judge["model"], log_every=200) if items else []
        kept = [it["claim"] for it, j in zip(items, js) if decide(j, judge["variant"], judge["thr"])]
        body = join_claims(kept) if kept else FALLBACK
        out.append({**r, "ideal_answer": _with_decision(r["ideal_answer"], body), "method": "M1",
                    "n_claims_before": len(items), "n_claims_kept": len(kept)})
    return out


def rewrite(claim: str, rec: dict, question: str, model: str, cfg: dict, cache: dict, f) -> str:
    key = f"{rec['qid']}|{model}|{hash_text(claim)}"
    if key in cache:
        return cache[key]["sentence"]
    tmpl = (ROOT / "prompts" / "rewrite_v1.txt").read_text()
    prompt = tmpl.format(snippets="\n".join(f"- {s}" for s in rec["snippets_used"]), question=question, claim=claim)
    res = ollama(model, prompt, cfg, temperature=0.0, seed=cfg["seed"],
                 num_ctx=8192 if len(prompt.split()) < 4000 else 16384)
    try:
        s = json.loads(res["text"]).get("sentence", "")
        s = s if isinstance(s, str) else ""
    except (ValueError, json.JSONDecodeError, AttributeError):
        s = ""
    rec_out = {"key": key, "sentence": s.strip(), "latency_s": res["latency_s"]}
    f.write(json.dumps(rec_out) + "\n")
    f.flush()
    cache[key] = rec_out
    return rec_out["sentence"]


def m2_rewrite(recs: list[dict], tag: str, judge: dict, split: str, rewrite_model_of=lambda r: r["model"]) -> list[dict]:
    cfg = load_config()
    qs = {q["id"]: q for q in load_split(split)}
    path = ROOT / "outputs" / f"rewrites_{tag}.jsonl"
    cache = load_cache(path)
    out = []
    with open(path, "a") as f:
        for r in recs:
            items = claim_items(r, tag)
            js = judge_claims(items, cfg, judge["cache"], judge["model"], log_every=200) if items else []
            final, n_rew, n_rew_ok = [], 0, 0
            for it, j in zip(items, js):
                if decide(j, judge["variant"], judge["thr"]):
                    final.append(it["claim"])
                    continue
                n_rew += 1
                new = rewrite(it["claim"], r, qs[r["qid"]]["question"], rewrite_model_of(r), cfg, cache, f)
                if len(new.split()) < 3:
                    continue
                [jn] = judge_claims([{"claim_id": claim_id(r["qid"], new, r["snippets_used"]), "claim": new,
                                      "snippets": r["snippets_used"]}], cfg, judge["cache"], judge["model"])
                if decide(jn, judge["variant"], judge["thr"]):
                    final.append(new)
                    n_rew_ok += 1
            body = join_claims(final) if final else FALLBACK
            out.append({**r, "ideal_answer": _with_decision(r["ideal_answer"], body), "method": "M2",
                        "n_claims_before": len(items), "n_rewritten": n_rew, "n_rewrite_kept": n_rew_ok})
    return out


def support_rows(recs: list[dict], tag: str, judge: dict) -> list[dict]:
    """Per-question support counts under `judge` (normally the EVAL judge)."""
    cfg = load_config()
    rows = []
    for r in recs:
        if r["ideal_answer"].strip() == FALLBACK or r["ideal_answer"].endswith(FALLBACK):
            rows.append({"qid": r["qid"], "type": r["type"], "n_claims": 0, "n_supported": 0, "fallback": True})
            continue
        items = claim_items(r, tag)
        js = judge_claims(items, cfg, judge["cache"], judge["model"], log_every=200) if items else []
        sup = [decide(j, judge["variant"], judge["thr"]) for j in js]
        rows.append({"qid": r["qid"], "type": r["type"], "n_claims": len(items), "n_supported": int(sum(sup)),
                     "fallback": False, "fuzzy_used": int(sum(1 for j in js if j["match"]["found"] and not j["match"]["exact"]))})
    return rows
