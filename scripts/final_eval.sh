#!/bin/sh
# Final scoring of every system (after eval_all.sh): B1, B2, M1, M1k, M2 on dev and test; B3; PubMedQA; M3;
# then tables, figures and docs. All model calls are cached, so this is fast and repeatable.
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
$PY -m src.main_eval --split dev --out main_dev --baseline dev_b1_llama_v3 dev_b1_qwen_v3 dev_b1_llama_v3 dev_b1_mistral_v3 \
    dev_b2_ensemble_v3 dev_m1_llama3 dev_m1k_llama3 dev_m2_llama3 dev_m2k_llama3 dev_m1_ensemble dev_m1k_ensemble dev_m2_ensemble dev_m2k_ensemble
$PY -m src.main_eval --split dev --out main_dev_vs_ens --baseline dev_b2_ensemble_v3 dev_b2_ensemble_v3 dev_m1_ensemble dev_m1k_ensemble dev_m2_ensemble dev_m2k_ensemble
$PY -m src.main_eval --split test --out main_test --baseline test_b1_llama3_v3 test_b1_qwen2_v3 test_b1_llama3_v3 test_b1_mistral_v3 \
    test_b2_ensemble_v3 test_m1_llama3 test_m1k_llama3 test_m2_llama3 test_m2k_llama3 test_m1_ensemble test_m1k_ensemble test_m2_ensemble test_m2k_ensemble
$PY -m src.main_eval --split test --out main_test_vs_ens --baseline test_b2_ensemble_v3 test_b2_ensemble_v3 test_m1_ensemble test_m1k_ensemble test_m2_ensemble test_m2k_ensemble
$PY -m src.main_eval --split test_b3 --out b3_test --baseline test_b3_llama3_k5 \
    test_b3_llama3_k1 test_b3_llama3_k3 test_b3_llama3_k5 test_b3_llama3_k10 test_b1_llama3_v3
$PY -m src.main_eval --split pubmedqa_test --out main_pqa --baseline pqa_b1_llama3_v3 pqa_b1_llama3_v3 pqa_m1_llama3
$PY -m src.m3_eval
$PY -m src.fallback_analysis test && $PY -m src.fallback_analysis dev
$PY -m src.robustness > /dev/null
# Robustness 3: re-score the test systems with the distilled open judge (only if it was trained: make open-judge)
if [ -d models/open_judge ]; then
  $PY -m src.main_eval --split test --out main_test_open --judge open --baseline test_b1_llama3_v3 test_b1_llama3_v3 \
      test_b2_ensemble_v3 test_m1_llama3 test_m1k_llama3 test_m2_llama3 test_m2k_llama3 \
      test_m1_ensemble test_m1k_ensemble test_m2_ensemble test_m2k_ensemble
fi
$PY -m src.costs && $PY -m src.report_table > /dev/null && $PY -m src.figures && $PY scripts/build_docs.py
echo FINAL_EVAL_DONE
