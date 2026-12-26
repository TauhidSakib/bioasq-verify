"""Back-test judge options on the 200 hand-labelled dev claims: accuracy vs cost vs speed.

Protocol: choose on half A, report held-out half B (same split as src/judge_agreement.py).
Batched configs check all claims of an answer in one call; only labelled claims are scored.
Usage: python scripts/judge_backtest.py [config ...]   (default: all configs)
"""
import json
import random
import sys

sys.path.insert(0, ".")
from src.claude_judge import judge_batched, judge_verdicts  # noqa: E402
from src.data_load import ROOT, load_config  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402
from src.pipeline import claim_items  # noqa: E402
from src.score_runs import load_run  # noqa: E402

cfg = load_config()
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
assert len(items) == len(meta), (len(items), len(meta))

clear = sorted(c for c, lab in labels.items() if lab != "unclear")
sh = clear[:]
random.Random(cfg["seed"]).shuffle(sh)
A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]

MODELS = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}
CONFIGS = {f"{mode}_{name}": (mode, mid) for name, mid in MODELS.items() for mode in ("claim", "batch")}
want = sys.argv[1:] or list(CONFIGS)

results = {}
path = ROOT / "results" / "judge_backtest.json"
if path.exists():
    results = json.loads(path.read_text())
for name in [n for n in want if n in CONFIGS]:
    mode, mid = CONFIGS[name]
    if mode == "claim":
        cache = "judge_claude_dev" if mid == "claude-opus-5-5" else f"judge_bt_claim_{name.split('_')[1]}"
        out = judge_verdicts(list(items.values()), cache, model=mid, workers=3)
    else:
        out = judge_batched(list(groups.values()), f"judge_bt_batch_{name.split('_')[1]}", model=mid, workers=3)
    pred = {c: out[c]["verdict"] == "supported" for c in clear}
    res = {part: agreement([pred[c] for c in ids], [labels[c] == "supported" for c in ids])
           for part, ids in [("A", A), ("B", B), ("all", clear)]}
    n_calls = len(items) if mode == "claim" else len(groups)
    cost = sum(out[c]["cost_usd"] or 0 for c in items) if mode == "claim" else None
    if mode == "batch":
        bc = [json.loads(l) for l in open(ROOT / "outputs" / f"judge_bt_batch_{name.split('_')[1]}.jsonl")]
        cost = sum(r["cost_usd"] or 0 for r in bc)
        n_claims_checked = sum(r["n_claims"] for r in bc)
    else:
        n_claims_checked = len(items)
    res["cost"] = {"calls": n_calls, "claims_checked": n_claims_checked, "total_usd": cost,
                   "usd_per_claim": cost / n_claims_checked,
                   "sec_per_claim": sum(out[c]["latency_s"] for c in items) / len(items)}
    results[name] = res
    path.write_text(json.dumps(results, indent=2))

print(f"{'config':14s} kappaA kappaB kappaAll  acc   unsupR  $/claim  s/claim")
for n, r in results.items():
    print(f"{n:14s} {r['A']['kappa']:.3f}  {r['B']['kappa']:.3f}  {r['all']['kappa']:.3f}  "
          f"{r['all']['accuracy']:.3f}  {r['all']['unsup_recall']:.3f}  {r['cost']['usd_per_claim']:.4f}  "
          f"{r['cost']['sec_per_claim']:.2f}")

# ---- MiniCheck (local, free) and cascades: MiniCheck first, Claude only where MiniCheck says "No" ----
if "minicheck" in want or not sys.argv[1:]:
    from src.minicheck import judge as mc_judge  # noqa: E402

    mc = mc_judge(list(items.values()), "judge_bt_minicheck")
    pred = {c: mc[c]["supported"] for c in clear}
    res = {part: agreement([pred[c] for c in ids], [labels[c] == "supported" for c in ids])
           for part, ids in [("A", A), ("B", B), ("all", clear)]}
    res["cost"] = {"usd_per_claim": 0.0, "sec_per_claim": sum(mc[c]["latency_s"] for c in items) / len(items)}
    results["minicheck"] = res
    for name in [n for n in results if n.startswith(("claim_", "batch_"))]:
        mode, mid = CONFIGS[name]
        if mode == "claim":
            cache = "judge_claude_dev" if mid == "claude-opus-5-5" else f"judge_bt_claim_{name.split('_')[1]}"
            cl = judge_verdicts(list(items.values()), cache, model=mid)
        else:
            cl = judge_batched(list(groups.values()), f"judge_bt_batch_{name.split('_')[1]}", model=mid)
        esc = [c for c in clear if not mc[c]["supported"]]
        pred = {c: (cl[c]["verdict"] == "supported") if c in esc else True for c in clear}
        r2 = {part: agreement([pred[c] for c in ids], [labels[c] == "supported" for c in ids])
              for part, ids in [("A", A), ("B", B), ("all", clear)]}
        frac = len(esc) / len(clear)
        r2["cost"] = {"escalated_share": frac, "usd_per_claim": frac * results[name]["cost"]["usd_per_claim"],
                      "sec_per_claim": res["cost"]["sec_per_claim"] + frac * results[name]["cost"]["sec_per_claim"]}
        results[f"cascade_mc>{name}"] = r2
    path.write_text(json.dumps(results, indent=2))
    print("\nwith MiniCheck:")
    for n in ["minicheck"] + [k for k in results if k.startswith("cascade")]:
        r = results[n]
        print(f"{n:24s} kappaB {r['B']['kappa']:.3f} kappaAll {r['all']['kappa']:.3f} acc {r['all']['accuracy']:.3f} "
              f"unsupR {r['all']['unsup_recall']:.3f} $/claim {r['cost']['usd_per_claim']:.4f} "
              f"esc {r['cost'].get('escalated_share', 0):.2f}")
