"""Back-test MiniCheck-Flan-T5-Large (local, free) on the 200 hand-labelled dev claims.

Threshold chosen on half A (max kappa over 0.05..0.95), reported on held-out half B (same split as the
other judges). Also a cascade: MiniCheck accepts confidently (p >= hi, chosen on A), Claude Haiku decides the rest.
Adds "minicheck_t5" and "cascade_mc_t5>claim_haiku" to results/judge_backtest.json.
"""
import json
import random
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.claude_judge import judge_verdicts  # noqa: E402
from src.data_load import ROOT, load_config  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402
from src.minicheck_hf import judge as mc_judge  # noqa: E402
from src.pipeline import claim_items  # noqa: E402
from src.score_runs import load_run  # noqa: E402

cfg = load_config()
labels = load_labels()
meta = [json.loads(l) for l in open(ROOT / "annotation" / "sample_meta.jsonl")]
recs = {(run, r["qid"]): r for run in {m["run"] for m in meta} for r in load_run(run)}
items = {}
for m in meta:
    for c in claim_items(recs[(m["run"], m["qid"])]):
        if c["claim_id"] == m["claim_id"]:
            items[m["claim_id"]] = c
clear = sorted(c for c, lab in labels.items() if lab != "unclear")
sh = clear[:]
random.Random(cfg["seed"]).shuffle(sh)
A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
gold = {c: labels[c] == "supported" for c in clear}

t = time.time()
mc = mc_judge(list(items.values()), "judge_bt_minicheck_t5")
sec = (time.time() - t) / len(items)
p = {c: mc[c]["p_support"] for c in clear}


def score(pred):
    return {part: agreement([pred[c] for c in ids], [gold[c] for c in ids]) for part, ids in [("A", A), ("B", B), ("all", clear)]}


grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
best = max(grid, key=lambda th: agreement([p[c] >= th for c in A], [gold[c] for c in A])["kappa"])
res = score({c: p[c] >= best for c in clear})
rng = np.random.default_rng(13)
idx = rng.integers(0, len(clear), size=(2000, len(clear)))
pa, ga = np.array([p[c] >= best for c in clear]), np.array([gold[c] for c in clear])
ks = [agreement(list(pa[i]), list(ga[i]))["kappa"] for i in idx]
res["all"]["kappa_ci"] = {"mean": res["all"]["kappa"], "lo": float(np.percentile(ks, 2.5)), "hi": float(np.percentile(ks, 97.5)), "n": len(clear)}
res["threshold"] = best
res["cost"] = {"usd_per_claim": 0.0, "sec_per_claim": sec}

hk = judge_verdicts(list(items.values()), "judge_bt_claim_haiku", model="claude-haiku-5-5")
hi = max(grid, key=lambda th: agreement([True if p[c] >= th else hk[c]["verdict"] == "supported" for c in A],
                                        [gold[c] for c in A])["kappa"])
casc = score({c: True if p[c] >= hi else hk[c]["verdict"] == "supported" for c in clear})
esc = sum(p[c] < hi for c in clear) / len(clear)
casc["threshold_accept"] = hi
casc["cost"] = {"escalated_share": esc, "usd_per_claim": esc * 0.0008}

path = ROOT / "results" / "judge_backtest.json"
allres = json.loads(path.read_text())
allres["minicheck_t5"] = res
allres["cascade_mc_t5>claim_haiku"] = casc
path.write_text(json.dumps(allres, indent=2))
for n, r in [("minicheck_t5", res), ("cascade_mc_t5>claim_haiku", casc)]:
    print(f"{n:28s} kappaA {r['A']['kappa']:.3f} kappaB {r['B']['kappa']:.3f} all {r['all']['kappa']:.3f} "
          f"acc {r['all']['accuracy']:.3f} unsupR {r['all']['unsup_recall']:.3f} cost {r['cost']}")
print("threshold", best, "cascade accept >=", hi)
