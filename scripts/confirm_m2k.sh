#!/bin/sh
# Pre-registered confirmation of M2k (prompts/CHANGELOG.md): jtrain and PubMedQA, llama3.1:8b, nothing tuned.
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
B=jtrain_b1_llama3_v3
for m in m1 m2 m2k; do $PY -m src.pipeline --split jtrain --base $B --method $m --out jtrain_${m}_llama3; done
$PY -m src.main_eval --split jtrain --out confirm_jtrain --baseline $B $B jtrain_m1_llama3 jtrain_m2_llama3 jtrain_m2k_llama3
P=pqa_b1_llama3_v3
for m in m2 m2k; do $PY -m src.pipeline --split pubmedqa_test --base $P --method $m --out pqa_${m}_llama3; done
$PY -m src.main_eval --split pubmedqa_test --out confirm_pqa --baseline $P $P pqa_m1_llama3 pqa_m2_llama3 pqa_m2k_llama3
echo CONFIRM_DONE
