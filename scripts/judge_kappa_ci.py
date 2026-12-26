"""Add bootstrap 95% CIs of Cohen's kappa (all clear labels) to results/judge_backtest.json.

Reads only cached judge outputs (no new model calls: every claim is already in the cache).
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src.claude_judge import judge_batched, judge_verdicts  # noqa: E402
from src.data_load import ROOT  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402
from src.pipeline import claim_items  # noqa: E402
from src.score_runs import load_run  # noqa: E402

labels = load_labels()
meta = [json.loads(l) for l in open(ROOT / "annotation" / "sample_meta.jsonl")]
runs = {m["run"] for m in meta}
recs = {(run, r["qid"]): r for run in runs for r in load_run(run)}
groups, items = {}, {}
for m in meta:
    rec = recs[(m["run"], m["qid"])]
    cl = claim_items(rec)
    gid = f"{m['run']}|{m['qid']}"
    groups[gid] = {"group_id": gid, "snippets": rec["snippets_used"],
                   "claims": [{"claim_id": c["claim_id"], "claim": c["claim"]} for c in cl]}
    for c in cl:
        if c["claim_id"] == m["claim_id"]:
            items[m["claim_id"]] = c
clear = sorted(c for c, lab in labels.items() if lab != "unclear")
gold = np.array([labels[c] == "supported" for c in clear])

path = ROOT / "results" / "judge_backtest.json"
res = json.loads(path.read_text())
rng = np.random.default_rng(13)
idx = rng.integers(0, len(clear), size=(2000, len(clear)))
for name, r in res.items():
    mode, size = name.split("_", 1) if "_" in name and not name.startswith("cascade") else (None, None)
    if mode not in ("claim", "batch"):
        continue
    mid = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}[size]
    if mode == "claim":
        cache = "judge_claude_dev" if size == "opus" else f"judge_bt_claim_{size}"
        out = judge_verdicts(list(items.values()), cache, model=mid)
    else:
        out = judge_batched(list(groups.values()), f"judge_bt_batch_{size}", model=mid)
    pred = np.array([out[c]["verdict"] == "supported" for c in clear])
    ks = [agreement(list(pred[i]), list(gold[i]))["kappa"] for i in idx]
    r["all"]["kappa_ci"] = {"mean": r["all"]["kappa"], "lo": float(np.percentile(ks, 2.5)),
                            "hi": float(np.percentile(ks, 97.5)), "n": len(clear)}
    print(f"{name:14s} kappa {r['all']['kappa']:.3f} [{r['all']['kappa_ci']['lo']:.3f}, {r['all']['kappa_ci']['hi']:.3f}]")
path.write_text(json.dumps(res, indent=2))
