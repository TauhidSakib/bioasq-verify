"""Run filter judge (qwen2.5:7b) and eval judge (gemma2:9b) on dev claims; labelled sample first."""
import json
import sys

sys.path.insert(0, ".")
from src.annotate import dev_claims  # noqa: E402
from src.data_load import load_config  # noqa: E402
from src.verify import judge_claims  # noqa: E402

cfg = load_config()
claims = {c["claim_id"]: c for c in dev_claims(["dev_b1_qwen_v3", "dev_b1_llama_v3", "dev_b1_mistral_v3"])}
sample = [json.loads(l)["claim_id"] for l in open("annotation/sample_meta.jsonl")]
rest = [cid for cid in claims if cid not in set(sample)]
for part, ids in [("sample", sample), ("rest", rest)]:
    items = [claims[i] for i in ids]
    for model, cache in [("qwen2.5:7b", "judge_filter_dev"), ("gemma2:9b", "judge_eval_dev")]:
        print(f"== {part}: {model} on {len(items)} claims", flush=True)
        judge_claims(items, cfg, cache, model, with_nli_any=True, log_every=50)
print("JUDGE_DEV_DONE", flush=True)
