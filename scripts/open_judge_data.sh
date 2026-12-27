#!/bin/sh
# Training data for the distilled open judge: answers to 600 'jtrain' questions (disjoint from dev and test)
# from two local generators, prompt v3, greedy. Claims are then labelled by the FILTER judge (Claude Sonnet).
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
$PY -m src.generate --split jtrain --model llama3.1:8b --run jtrain_b1_llama3_v3 --prompt v3
$PY -m src.generate --split jtrain --model qwen2.5:7b --run jtrain_b1_qwen2_v3 --prompt v3
$PY -m src.open_judge label
echo OPEN_JUDGE_DATA_DONE
