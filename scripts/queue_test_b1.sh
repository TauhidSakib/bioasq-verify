#!/bin/sh
# Wait for the dev judge, then generate test-set B1 answers (frozen prompt v3, all snippets).
cd "$(dirname "$0")/.."
while pgrep -f "scripts/judge_dev.py" >/dev/null; do sleep 30; done
for m in qwen2.5:7b llama3.1:8b mistral:7b; do
  n=$(echo $m | cut -d: -f1 | cut -d. -f1)
  .venv/bin/python -m src.generate --split test --model $m --run test_b1_${n}_v3 --prompt v3 || echo "FAILED $m"
done
echo TEST_B1_DONE
