"""Score cached runs in outputs/ and write results/<name>.json with bootstrap CIs."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .data_load import ROOT, load_split
from .evaluate import per_question, yesno_macro_f1
from .stats import boot_ci, boot_macro_f1


def load_run(name: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "outputs" / f"{name}.jsonl").read_text().splitlines() if l.strip()]


def summarise(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for m in ["rouge2", "rouge_su4", "words", "latency_s", "r155_2_f", "r155_2_r", "r155_su4_f", "r155_su4_r"]:
        if m in rows[0]:
            out[m] = boot_ci([r[m] for r in rows])
    yn = [r for r in rows if r["type"] == "yesno"]
    if yn:
        out["yesno_acc"] = boot_ci([r["yn_correct"] for r in yn])
        out["yesno_macro_f1"] = boot_macro_f1([r["yn_pred"] for r in yn], [r["yn_gold"] for r in yn], yesno_macro_f1)
    fa = [r for r in rows if r["type"] == "factoid"]
    if fa:
        for m in ["strict", "lenient", "rr"]:
            out[f"factoid_{m}"] = boot_ci([r[m] for r in fa])
    li = [r for r in rows if r["type"] == "list"]
    if li:
        out["list_f1"] = boot_ci([r["list_f1"] for r in li])
    out["by_type_rouge_su4"] = {t: float(np.mean([r["rouge_su4"] for r in rows if r["type"] == t]))
                                for t in sorted({r["type"] for r in rows})}
    return out


def score(run_names: list[str], split: str) -> dict:
    qs = {q["id"]: q for q in load_split(split)}
    res = {}
    for name in run_names:
        recs = load_run(name)
        rows = [per_question(r, qs[r["qid"]]) for r in recs]
        s = summarise(rows)
        s["parse_fail"] = sum(not r.get("parsed_ok", True) for r in recs)
        res[name] = s
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    r = score(a.runs, a.split)
    (ROOT / "results" / f"{a.out}.json").write_text(json.dumps(r, indent=2))
    for n, s in r.items():
        print(f"{n:22s} n={s['n']} R2={s['rouge2']['mean']:.4f} SU4={s['rouge_su4']['mean']:.4f} "
              f"words={s['words']['mean']:.1f} yn_acc={s.get('yesno_acc', {}).get('mean', float('nan')):.3f} "
              f"MRR={s.get('factoid_rr', {}).get('mean', float('nan')):.3f} listF1={s.get('list_f1', {}).get('mean', float('nan')):.3f} "
              f"lat={s['latency_s']['mean']:.2f}s parse_fail={s['parse_fail']}")


def build_ensemble(runs: list[str], out_name: str) -> None:
    """Combine per-model runs (same split) into outputs/<out_name>.jsonl with the B2 rule."""
    from .ensemble import combine
    by_q = {}
    for name in runs:
        for r in load_run(name):
            by_q.setdefault(r["qid"], []).append(r)
    with open(ROOT / "outputs" / f"{out_name}.jsonl", "w") as f:
        for qid in sorted(by_q):
            recs = by_q[qid]
            assert len(recs) == len(runs), qid
            c = combine(recs)
            c.update(parsed_ok=all(r["parsed_ok"] for r in recs), key=f"{qid}|ensemble")
            f.write(json.dumps(c) + "\n")
