"""Robustness checks on the test results (no new model calls; reads results/*_perq.jsonl).

1. Per question type: paired ΔSU4 and Δunsupported-claims-per-answer of each method vs its baseline.
2. Multiple comparisons: Holm-Bonferroni over the primary test comparisons
   (4 methods x 2 bases x 2 metrics = 16 tests), using two-sided paired-bootstrap p-values.
Writes results/robustness_test.json.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .data_load import ROOT
from .stats import N_BOOT, paired_boot

PAIRS = {"main_test": "test_b1_llama3_v3", "main_test_vs_ens": "test_b2_ensemble_v3"}
METHODS = ["m1", "m1k", "m2", "m2k"]
METRICS = {"rouge_su4": "ΔSU4", "n_unsup": "Δunsupported/answer"}


def _rows(name):
    by = defaultdict(dict)
    for l in open(ROOT / "results" / f"{name}_perq.jsonl"):
        r = json.loads(l)
        by[r["run"]][r["qid"]] = r
    return by


def p_two_sided(a, b, seed=13) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.any():
        return 1.0
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    p = 2 * min(np.mean(m <= 0), np.mean(m >= 0))
    return float(min(1.0, max(p, 1 / N_BOOT)))


def holm(ps: dict[str, float], alpha=0.05) -> dict[str, dict]:
    order = sorted(ps, key=ps.get)
    out, m, stop = {}, len(ps), False
    for i, k in enumerate(order):
        thr = alpha / (m - i)
        rej = not stop and ps[k] <= thr
        stop = stop or not rej
        out[k] = {"p": ps[k], "holm_threshold": thr, "reject_h0": rej}
    return out


def main():
    res = {"by_type": {}, "holm": {}}
    ps = {}
    for name, base in PAIRS.items():
        by = _rows(name)
        b = by[base]
        fam = base.split("_")[2]
        for m in METHODS:
            run = f"test_{m}_{'llama3' if fam == 'llama3' else 'ensemble'}"
            if run not in by:
                continue
            r = by[run]
            q = sorted(set(r) & set(b))
            for met in METRICS:
                ps[f"{run} vs {base}: {met}"] = p_two_sided([r[i][met] for i in q], [b[i][met] for i in q])
            per_t = {}
            for t in ["yesno", "factoid", "list", "summary"]:
                qt = [i for i in q if b[i]["type"] == t]
                per_t[t] = {"n": len(qt), **{met: paired_boot([r[i][met] for i in qt], [b[i][met] for i in qt])
                                             for met in METRICS}}
            res["by_type"][f"{run} vs {base}"] = per_t
    res["holm"] = holm(ps)
    n_rej = sum(v["reject_h0"] for v in res["holm"].values())
    res["holm_summary"] = {"tests": len(ps), "rejected": n_rej}
    (ROOT / "results" / "robustness_test.json").write_text(json.dumps(res, indent=2))
    for k, v in res["holm"].items():
        print(f"{k:60s} p={v['p']:.4f} holm_thr={v['holm_threshold']:.4f} {'REJECT' if v['reject_h0'] else '-'}")
    for k, v in res["by_type"].items():
        print(k, {t: (round(x["rouge_su4"]["mean"], 4), x["rouge_su4"]["significant"],
                      round(x["n_unsup"]["mean"], 3), x["n_unsup"]["significant"]) for t, x in v.items()})


if __name__ == "__main__":
    main()
