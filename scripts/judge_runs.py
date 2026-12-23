"""Judge every claim of the given runs with one judge and cache raw signals.

Usage: python scripts/judge_runs.py {filter|eval} <cache_suffix> <run> [<run> ...]
filter judge = qwen2.5:7b quote + NLI (used inside M1/M2)
eval judge   = gemma2:9b quote + NLI (used only to measure support)
Claims shared between runs are judged once (cache key = question, claim, snippets).
"""
import sys

sys.path.insert(0, ".")
from src.data_load import load_config  # noqa: E402
from src.pipeline import claim_items  # noqa: E402
from src.score_runs import load_run  # noqa: E402
from src.verify import judge_claims  # noqa: E402

JUDGES = {"filter": "qwen2.5:7b", "eval": "gemma2:9b"}

role, suffix, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
items, seen = [], set()
for run in runs:
    for r in load_run(run):
        for it in claim_items(r):
            if it["claim_id"] not in seen:
                seen.add(it["claim_id"])
                items.append(it)
print(f"== {role} judge ({JUDGES[role]}) on {len(items)} unique claims from {runs}", flush=True)
judge_claims(items, load_config(), f"judge_{role}_{suffix}", JUDGES[role], log_every=200)
print(f"JUDGE_DONE {role} {suffix}", flush=True)
