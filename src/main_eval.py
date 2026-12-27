"""Main evaluation: support (EVAL judge) + ROUGE for every system, with paired tests vs a baseline.

python -m src.main_eval --split test --out main_test --baseline test_b1_llama3_v3 RUN [RUN ...]

Per question:
  n_claims, n_unsup (claims the EVAL judge does not accept), fully_supported (n_unsup == 0 and not
  a fallback), fallback (answer replaced by the "evidence does not answer" sentence).
Reported per system (bootstrap 95% CI over questions, 2000 resamples):
  support_rate  = sum supported / sum claims (micro; fallback answers have 0 claims)
  unsup_per_q   = mean unsupported claims per answer
  fully_sup     = share of answers whose every claim is supported (fallbacks count as NOT fully supported)
  fallback_rate, ROUGE-2, ROUGE-SU4, words, exact-answer metrics.
Paired (system minus baseline, same questions): SU4, ROUGE-2, unsup_per_q, fully_sup.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .data_load import ROOT, load_config, load_split
from .evaluate import per_question
from .judges import judge_cost
from .pipeline import FALLBACK, claim_items, support_rows
from .score_runs import load_run, summarise
from .stats import N_BOOT, paired_boot


def ratio_ci(num, den, n_boot: int = N_BOOT, seed: int = 13) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return {"mean": float(num.sum() / max(den.sum(), 1)), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": int(len(num))}


def system_rows(run: str, split: str, judge: dict) -> list[dict]:
    qs = {q["id"]: q for q in load_split(split)}
    recs = [r for r in load_run(run) if r["qid"] in qs]  # e.g. B1 (all snippets) restricted to the B3 subset
    sup = {s["qid"]: s for s in support_rows(recs, judge)}
    rows = []
    for r in recs:
        row = per_question(r, qs[r["qid"]])
        s = sup[r["qid"]]
        row.update(n_claims=s["n_claims"], n_sup=s["n_supported"], n_unsup=s["n_claims"] - s["n_supported"],
                   fallback=float(s["fallback"]),
                   fully_sup=float(not s["fallback"] and s["n_claims"] == s["n_supported"]))
        rows.append(row)
    return sorted(rows, key=lambda x: x["qid"])


def summarise_support(rows: list[dict]) -> dict:
    from .stats import boot_ci
    return {"support_rate": ratio_ci([r["n_sup"] for r in rows], [r["n_claims"] for r in rows]),
            "unsup_per_q": boot_ci([r["n_unsup"] for r in rows]),
            "fully_sup": boot_ci([r["fully_sup"] for r in rows]),
            "fallback_rate": boot_ci([r["fallback"] for r in rows]),
            "claims_per_q": boot_ci([r["n_claims"] for r in rows])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--judge", default="eval")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    judge = load_config()["judges"][a.judge]
    per = {run: system_rows(run, a.split, judge) for run in a.runs}
    res = {"split": a.split, "judge": judge, "baseline": a.baseline, "systems": {}}
    for run, rows in per.items():
        s = summarise(rows)
        s.update(summarise_support(rows))
        qids = {r["qid"] for r in rows}
        ids = {it["claim_id"] for r in load_run(run) if r["qid"] in qids and not r["ideal_answer"].strip().endswith(FALLBACK)
               for it in claim_items(r)}
        s["eval_judge_cost_usd"] = judge_cost(judge, ids)
        if a.baseline and run != a.baseline:
            b = {r["qid"]: r for r in per[a.baseline]}
            common = [r for r in rows if r["qid"] in b]
            s["paired_vs_baseline"] = {m: paired_boot([r[m] for r in common], [b[r["qid"]][m] for r in common])
                                       for m in ["rouge_su4", "rouge2", "n_unsup", "fully_sup", "words",
                                                 "r155_su4_f", "r155_2_f", "r155_su4_r"]}
        res["systems"][run] = s
    (ROOT / "results" / f"{a.out}.json").write_text(json.dumps(res, indent=2))
    with open(ROOT / "results" / f"{a.out}_perq.jsonl", "w") as f:
        for run, rows in per.items():
            for r in rows:
                f.write(json.dumps({"run": run, **{k: v for k, v in r.items() if not isinstance(v, list)}}) + "\n")
    for run, s in res["systems"].items():
        p = s.get("paired_vs_baseline", {})
        d = (f" | dSU4 {p['rouge_su4']['mean']:+.4f} [{p['rouge_su4']['lo']:+.4f},{p['rouge_su4']['hi']:+.4f}]"
             f" dUnsup {p['n_unsup']['mean']:+.3f} [{p['n_unsup']['lo']:+.3f},{p['n_unsup']['hi']:+.3f}]") if p else ""
        print(f"{run:28s} n={s['n']} sup={s['support_rate']['mean']:.3f} [{s['support_rate']['lo']:.3f},"
              f"{s['support_rate']['hi']:.3f}] full={s['fully_sup']['mean']:.3f} fb={s['fallback_rate']['mean']:.3f} "
              f"SU4={s['rouge_su4']['mean']:.4f} words={s['words']['mean']:.1f}{d}")


if __name__ == "__main__":
    main()
