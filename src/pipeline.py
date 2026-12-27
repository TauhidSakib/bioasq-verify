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
from .judges import run_judge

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


def _all_items(recs: list[dict]) -> dict[str, list[dict]]:
    return {r["qid"]: claim_items(r) for r in recs}


def m1_drop(recs: list[dict], tag: str, judge: dict, keep_if_empty: bool = False) -> list[dict]:
    """Drop every claim the FILTER judge does not accept; FALLBACK if none is left.
    keep_if_empty (method M1k): if no claim is accepted, keep the original answer unchanged and flag it."""
    per_q = _all_items(recs)
    ok = run_judge(judge, [it for its in per_q.values() for it in its])
    out = []
    for r in recs:
        items = per_q[r["qid"]]
        kept = [it["claim"] for it in items if ok[it["claim_id"]]]
        if not kept and keep_if_empty:
            out.append({**r, "method": "M1k", "flag_unverified": bool(items),
                        "n_claims_before": len(items), "n_claims_kept": 0})
            continue
        body = join_claims(kept) if kept else FALLBACK
        out.append({**r, "ideal_answer": _with_decision(r["ideal_answer"], body), "method": "M1k" if keep_if_empty else "M1",
                    "n_claims_before": len(items), "n_claims_kept": len(kept), "flag_unverified": False})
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


def rewrite_model(rec: dict) -> str:
    gens = load_config()["models"]["generators"]
    for m in (rec.get("ideal_from"), rec.get("model")):
        if m in gens:
            return m
    return "llama3.1:8b"


def m2_rewrite(recs: list[dict], tag: str, judge: dict, split: str, keep_if_empty: bool = False) -> list[dict]:
    """Keep accepted claims; rewrite rejected ones from the evidence, keep a rewrite only if the
    FILTER judge accepts it (one rewrite attempt per claim).
    keep_if_empty (method M2k): if nothing survives, keep the original answer unchanged and flag it
    instead of the fallback. M2k reuses M2's rewrite cache (same prompt, model and seed)."""
    cfg = load_config()
    qs = {q["id"]: q for q in load_split(split)}
    per_q = _all_items(recs)
    ok = run_judge(judge, [it for its in per_q.values() for it in its])
    path = ROOT / "outputs" / f"rewrites_{tag}.jsonl"
    cache = load_cache(path)
    new_of = {}
    n_done = 0
    with open(path, "a") as f:
        for r in recs:
            for it in per_q[r["qid"]]:
                if not ok[it["claim_id"]]:
                    new_of[it["claim_id"]] = rewrite(it["claim"], r, qs[r["qid"]]["question"], rewrite_model(r),
                                                     cfg, cache, f)
                    n_done += 1
                    if n_done % 100 == 0:
                        print(f"[rewrites_{tag}] {n_done}", flush=True)
    new_items = {}
    for r in recs:
        for it in per_q[r["qid"]]:
            s = new_of.get(it["claim_id"], "")
            if len(s.split()) >= 3:
                new_items[it["claim_id"]] = {"claim_id": claim_id(r["qid"], s, r["snippets_used"]), "claim": s,
                                             "snippets": r["snippets_used"]}
    ok2 = run_judge(judge, list({v["claim_id"]: v for v in new_items.values()}.values()))
    out = []
    for r in recs:
        final, n_rew, n_ok = [], 0, 0
        for it in per_q[r["qid"]]:
            if ok[it["claim_id"]]:
                final.append(it["claim"])
                continue
            n_rew += 1
            ni = new_items.get(it["claim_id"])
            if ni and ok2[ni["claim_id"]]:
                final.append(ni["claim"])
                n_ok += 1
        if not final and keep_if_empty:
            out.append({**r, "method": "M2k", "flag_unverified": bool(per_q[r["qid"]]),
                        "n_claims_before": len(per_q[r["qid"]]), "n_rewritten": n_rew, "n_rewrite_kept": 0})
            continue
        body = join_claims(final) if final else FALLBACK
        out.append({**r, "ideal_answer": _with_decision(r["ideal_answer"], body),
                    "method": "M2k" if keep_if_empty else "M2", "flag_unverified": False,
                    "n_claims_before": len(per_q[r["qid"]]), "n_rewritten": n_rew, "n_rewrite_kept": n_ok})
    return out


def support_rows(recs: list[dict], judge: dict) -> list[dict]:
    """Per-question support counts under `judge` (normally the EVAL judge)."""
    per_q = {}
    for r in recs:
        body = r["ideal_answer"].strip()
        per_q[r["qid"]] = [] if body.endswith(FALLBACK) else claim_items(r)
    ok = run_judge(judge, list({it["claim_id"]: it for its in per_q.values() for it in its}.values()))
    rows = []
    for r in recs:
        its = per_q[r["qid"]]
        rows.append({"qid": r["qid"], "type": r["type"], "n_claims": len(its),
                     "n_supported": int(sum(ok[it["claim_id"]] for it in its)),
                     "fallback": r["ideal_answer"].strip().endswith(FALLBACK)})
    return rows


def main():
    """python -m src.pipeline --split dev --base dev_b1_llama_v3 --method m1 --out dev_m1_llama3"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--method", choices=["m1", "m1k", "m2", "m2k"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", default="filter", help="key under config.yaml judges")
    a = ap.parse_args()
    from .score_runs import load_run
    judge = load_config()["judges"][a.judge]
    recs = load_run(a.base)
    if a.method in ("m1", "m1k"):
        out = m1_drop(recs, a.out, judge, keep_if_empty=a.method == "m1k")
    else:
        out = m2_rewrite(recs, a.out.replace("_m2k_", "_m2_"), judge, a.split, keep_if_empty=a.method == "m2k")
    with open(ROOT / "outputs" / f"{a.out}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps({**r, "base_run": a.base, "filter_judge": judge}) + "\n")
    n_fb = sum(r["ideal_answer"].strip().endswith(FALLBACK) for r in out)
    print(f"METHOD_DONE {a.out} n={len(out)} fallback={n_fb}", flush=True)


if __name__ == "__main__":
    main()
