"""M3 evaluation: selective accuracy vs coverage for exact answers (yes/no, factoid top-1).

Samples: outputs/test_m3_llama3_s{1..4}.jsonl (llama3.1:8b, temperature 0.7, seeds 1-4, one seed set;
the planned 3 seed sets were cut for compute). Compared with the greedy (t=0) B1 llama answer.
Bootstrap CIs over questions. Writes results/m3_test.json.
"""
from __future__ import annotations

import json

from .abstain import coverage_curve, vote
from .data_load import ROOT, load_split
from .evaluate import factoid_scores
from .score_runs import load_run
from .stats import boot_ci


def correct(qtype: str, ans: str | None, gold) -> float:
    if ans is None:
        return 0.0
    if qtype == "yesno":
        g = gold.lower() if isinstance(gold, str) else gold
        return float(ans == g)
    return factoid_scores([ans], gold)["strict"]


def main():
    qs = {q["id"]: q for q in load_split("test")}
    samples = {}
    for s in (1, 2, 3, 4):
        for r in load_run(f"test_m3_llama3_s{s}"):
            samples.setdefault(r["qid"], {})[s] = r
    greedy = {r["qid"]: r for r in load_run("test_b1_llama3_v3")}
    res = {"n_samples": 4, "seed_sets": 1, "by_type": {}}
    for t in ("yesno", "factoid"):
        rows = []
        for qid, ss in sorted(samples.items()):
            if qs[qid]["type"] != t:
                continue
            ans, agree, _ = vote(t, [ss[s]["exact_answer"] for s in (1, 2, 3, 4)])
            g = greedy[qid]["exact_answer"]
            g_ok = correct(t, g, qs[qid]["exact_answer"]) if t == "yesno" else \
                factoid_scores(g if isinstance(g, list) else [], qs[qid]["exact_answer"])["strict"]
            rows.append({"qid": qid, "agreement": agree, "correct": correct(t, ans, qs[qid]["exact_answer"]),
                         "greedy_correct": g_ok})
        curve = coverage_curve(rows)
        for c in curve:
            kept = [r["correct"] for r in rows if r["agreement"] >= c["min_agreement"]]
            c["selective_accuracy_ci"] = boot_ci(kept) if kept else None
        res["by_type"][t] = {"n": len(rows), "greedy_accuracy": boot_ci([r["greedy_correct"] for r in rows]),
                             "vote_accuracy_all": boot_ci([r["correct"] for r in rows]), "curve": curve}
    (ROOT / "results" / "m3_test.json").write_text(json.dumps(res, indent=2))
    for t, d in res["by_type"].items():
        print(f"{t}: n={d['n']} greedy acc {d['greedy_accuracy']['mean']:.3f} vote@4 acc {d['vote_accuracy_all']['mean']:.3f}")
        for c in d["curve"]:
            ci = c["selective_accuracy_ci"]
            print(f"   agree>={c['min_agreement']}: coverage {c['coverage']:.3f}  sel.acc "
                  f"{ci['mean']:.3f} [{ci['lo']:.3f},{ci['hi']:.3f}]" if ci else "   none")


if __name__ == "__main__":
    main()
