"""Validate Claude (Opus 5.5, verdict + verified quote) on the 200 hand-labelled dev claims."""
import csv
import json
import random
import sys

sys.path.insert(0, ".")
from src.claude_judge import judge_verdicts, supported  # noqa: E402
from src.data_load import ROOT, load_config  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402

cfg = load_config()
labels = load_labels()
rows = list(csv.DictReader(open(ROOT / "annotation" / "claims_to_label.csv")))
items = [{"claim_id": r["claim_id"], "claim": r["claim"],
          "snippets": [s[2:] if s.startswith("- ") else s for s in r["snippets"].split("\n\n")]} for r in rows]
recs = judge_verdicts(items, "judge_claude_dev", workers=3)
clear = sorted(c for c, lab in labels.items() if lab != "unclear")
sh = clear[:]
random.Random(cfg["seed"]).shuffle(sh)
A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
out = {}
for name, nq in [("claude_verdict+quote", True), ("claude_verdict_only", False)]:
    out[name] = {part: agreement([supported(recs[c], nq) for c in ids], [labels[c] == "supported" for c in ids])
                 for part, ids in [("A", A), ("B", B), ("all", clear)]}
cost = sum(r["cost_usd"] or 0 for r in recs.values())
out["cost"] = {"calls": len(recs), "total_cost_usd_list_price": cost,
               "output_tokens": sum(r["output_tokens"] or 0 for r in recs.values()),
               "quote_found": sum(r["match"]["found"] for r in recs.values()),
               "fuzzy": sum(r["match"]["found"] and not r["match"]["exact"] for r in recs.values())}
(ROOT / "results" / "judge_claude_dev.json").write_text(json.dumps(out, indent=2))
for n in ("claude_verdict+quote", "claude_verdict_only"):
    o = out[n]
    print(f"{n:24s} kappaA {o['A']['kappa']:.3f} kappaB {o['B']['kappa']:.3f} kappaAll {o['all']['kappa']:.3f} "
          f"acc {o['all']['accuracy']:.3f} unsupP {o['all']['unsup_precision']:.3f} unsupR {o['all']['unsup_recall']:.3f} "
          f"judgeSup {o['all']['judge_support_rate']:.3f}")
print(json.dumps(out["cost"]))
