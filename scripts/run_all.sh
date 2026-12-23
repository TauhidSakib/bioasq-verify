#!/bin/sh
# Every generation and judge call of the study. All calls are cached in outputs/,
# so re-running only does what is missing. Each stage is retried up to 5 times.
# Stages that need the hand-label-chosen judge setting (M1/M2) are in run_methods.sh.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
G="$PY -m src.generate --prompt v3"

retry() {
  for i in 1 2 3 4 5; do
    "$@" && return 0
    echo "RETRY $i: $*"; sleep 30
  done
  echo "FAILED: $*"; return 1
}

echo "STAGE 1: B1 test, 3 models, all snippets"
retry $G --split test --model qwen2.5:7b  --run test_b1_qwen2_v3
retry $G --split test --model llama3.1:8b --run test_b1_llama3_v3
retry $G --split test --model mistral:7b  --run test_b1_mistral_v3

echo "STAGE 2: B2 ensemble (no model calls)"
retry $PY -c "import sys; sys.path.insert(0,'.'); from src.score_runs import build_ensemble; build_ensemble(['test_b1_qwen2_v3','test_b1_llama3_v3','test_b1_mistral_v3'],'test_b2_ensemble_v3')"

echo "STAGE 3: judges on B1/B2 test claims"
retry $PY scripts/judge_runs.py filter test test_b1_llama3_v3 test_b2_ensemble_v3
retry $PY scripts/judge_runs.py eval test test_b1_qwen2_v3 test_b1_llama3_v3 test_b1_mistral_v3

echo "STAGE 4: B3 context length, best dev model (llama3.1:8b), 200-question test subset"
for k in 1 3 5 10; do
  retry $G --split test_b3 --model llama3.1:8b --k $k --run test_b3_llama3_k$k
done
retry $PY scripts/judge_runs.py eval test test_b3_llama3_k1 test_b3_llama3_k3 test_b3_llama3_k5 test_b3_llama3_k10

echo "STAGE 5: M3 abstention samples (yes/no + factoid), temperature 0.7, seeds 1-4"
for s in 1 2 3 4; do
  retry $G --split test --model llama3.1:8b --temperature 0.7 --seed $s --types yesno factoid --run test_m3_llama3_s$s
done

echo "STAGE 6: PubMedQA, best dev model"
retry $G --split pubmedqa_test --model llama3.1:8b --run pqa_b1_llama3_v3
retry $PY scripts/judge_runs.py filter pqa pqa_b1_llama3_v3
retry $PY scripts/judge_runs.py eval pqa pqa_b1_llama3_v3

echo "RUN_ALL_DONE"
