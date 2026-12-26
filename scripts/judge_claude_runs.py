"""EVAL judge (claude-haiku-5-5, verdict_v1, per claim) on every claim of the given runs.

Usage: python scripts/judge_claude_runs.py <cache_suffix> <run> [<run> ...]
Claims shared between runs are judged once (key = question, claim, snippets). Cost is logged per call.
"""
import sys

sys.path.insert(0, ".")
from src.claude_judge import judge_verdicts  # noqa: E402
from src.pipeline import claim_items  # noqa: E402
from src.score_runs import load_run  # noqa: E402

EVAL_MODEL = "claude-haiku-5-5"
suffix, runs = sys.argv[1], sys.argv[2:]
items, seen = [], set()
for run in runs:
    for r in load_run(run):
        for it in claim_items(r):
            if it["claim_id"] not in seen:
                seen.add(it["claim_id"])
                items.append(it)
print(f"== claude eval judge ({EVAL_MODEL}) on {len(items)} unique claims from {runs}", flush=True)
recs = judge_verdicts(items, f"judge_claude_{suffix}", model=EVAL_MODEL, workers=4, log_every=200)
print(f"CLAUDE_JUDGE_DONE {suffix} cost_usd={sum(r['cost_usd'] or 0 for r in recs.values()):.2f}", flush=True)
