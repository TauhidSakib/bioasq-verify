"""Logged Claude usage per cache (list price reported by the Claude CLI; on a subscription it is not
billed unless extra usage is on). Writes results/costs.json."""
from __future__ import annotations

import glob
import json
import os

from .data_load import ROOT

ROLE = {"judge_claude_dev": "dev back-test (Opus 5.5, per claim)", "judge_bt_claim_sonnet": "dev back-test",
        "judge_bt_claim_haiku": "dev back-test (= EVAL config)", "judge_bt_batch_haiku": "dev back-test",
        "judge_bt_batch_sonnet": "dev back-test", "judge_bt_batch_opus": "dev back-test",
        "judge_claude_test": "EVAL judge, test B1/B2", "judge_claude_b3": "EVAL judge, B3",
        "judge_claude_eval": "EVAL judge, merged cache (all splits)",
        "judge_claude_filter": "FILTER judge inside M1/M2 (Sonnet 5.5)"}


def main():
    res = {}
    for p in sorted(glob.glob(str(ROOT / "outputs" / "judge_*.jsonl"))) + [str(ROOT / "annotation" / "error_sample.jsonl")]:
        name = os.path.basename(p)[:-6]
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        costs = [r.get("cost_usd") for r in rows if "cost_usd" in r]
        if not costs:
            continue
        toks = {k: sum(r.get(k) or 0 for r in rows) for k in ("input_tokens", "cache_read_tokens",
                                                               "cache_write_tokens", "output_tokens")}
        res[name] = {"role": ROLE.get(name, "error analysis (Sonnet 5.5)" if name == "error_sample" else ""),
                     "calls": len(costs), "usd_list_price": round(sum(c or 0 for c in costs), 4), **toks}
    # caches share rows (merged EVAL cache; filter cache seeded with the Sonnet back-test): total over unique rows
    uniq = set()
    for p in glob.glob(str(ROOT / "outputs" / "judge_*.jsonl")) + [str(ROOT / "annotation" / "error_sample.jsonl")]:
        if os.path.exists(p):
            uniq |= {l.strip() for l in open(p) if l.strip()}
    total = sum(json.loads(l).get("cost_usd") or 0 for l in uniq)
    refused = {json.loads(l).get("claim_id") for l in uniq if '"verdict": "refused"' in l}
    out = {"per_cache": res, "total_usd_list_price": round(total, 2),
           "refused_claims": len(refused), "judged_claims_unique": len({json.loads(l).get("claim_id") for l in uniq})}
    (ROOT / "results" / "costs.json").write_text(json.dumps(out, indent=2))
    for k, v in res.items():
        print(f"{k:24s} {v['calls']:5d} calls  ${v['usd_list_price']:.2f}  {v['role']}")
    print(f"TOTAL over unique calls ${out['total_usd_list_price']:.2f}")


if __name__ == "__main__":
    main()
