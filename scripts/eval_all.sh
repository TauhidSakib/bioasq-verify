#!/bin/sh
# M1/M2 + all evaluation from cached outputs. Resumable: every judge/rewrite call is cached in outputs/.
# Order: M1 + eval (dev first as a sanity check, then test, B3, PubMedQA), M3, then M2 (needs Ollama for rewrites).
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%H:%M:%S')] $*"; }
retry() { n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; log "retry $n: $*"; sleep 30; done; }

# merge Claude eval-judge caches (same model, prompt, effort and claim key) into the cache config.yaml names
touch outputs/judge_claude_eval.jsonl
for f in judge_bt_claim_haiku judge_claude_test judge_claude_b3; do
  [ -f outputs/$f.jsonl ] && cat outputs/$f.jsonl; done | cat - outputs/judge_claude_eval.jsonl \
  | awk '!seen[$0]++' > outputs/.eval_merge.jsonl && mv outputs/.eval_merge.jsonl outputs/judge_claude_eval.jsonl

base() { if [ $1 = dev ]; then echo "dev_b1_llama_v3 dev_b2_ensemble_v3"; else echo "test_b1_llama3_v3 test_b2_ensemble_v3"; fi; }
b1()   { if [ $1 = dev ]; then echo "dev_b1_qwen_v3 dev_b1_llama_v3 dev_b1_mistral_v3"; else echo "test_b1_qwen2_v3 test_b1_llama3_v3 test_b1_mistral_v3"; fi; }
evalsplit() {  # $1 split, $2 extra systems
  set -- $1 "$2"; L=$(base $1 | cut -d' ' -f1); E=$(base $1 | cut -d' ' -f2)
  log "STAGE $1 main eval"
  retry $PY -m src.main_eval --split $1 --out main_$1 --baseline $L $(b1 $1) $E $2
  log "STAGE $1 paired vs ensemble"
  retry $PY -m src.main_eval --split $1 --out main_$1_vs_ens --baseline $E $E $(echo $2 | tr ' ' '\n' | grep ensemble | tr '\n' ' ')
}

for split in ${SPLITS:-dev test}; do
  L=$(base $split | cut -d' ' -f1); E=$(base $split | cut -d' ' -f2)
  log "STAGE $split m1"
  retry $PY -m src.pipeline --split $split --base $L --method m1 --out ${split}_m1_llama3
  retry $PY -m src.pipeline --split $split --base $E --method m1 --out ${split}_m1_ensemble
  evalsplit $split "${split}_m1_llama3 ${split}_m1_ensemble"
done

log "STAGE b3 eval"
retry $PY -m src.main_eval --split test_b3 --out b3_test --baseline test_b3_llama3_k5 \
    test_b3_llama3_k1 test_b3_llama3_k3 test_b3_llama3_k5 test_b3_llama3_k10 test_b1_llama3_v3
log "STAGE pqa"
retry $PY -m src.pipeline --split pubmedqa_test --base pqa_b1_llama3_v3 --method m1 --out pqa_m1_llama3
retry $PY -m src.main_eval --split pubmedqa_test --out main_pqa --baseline pqa_b1_llama3_v3 pqa_b1_llama3_v3 pqa_m1_llama3
log "STAGE m3"; $PY -m src.m3_eval
log "M1_EVAL_DONE"

[ "${SKIP_M2:-0}" = 1 ] && exit 0
for split in ${SPLITS:-dev test}; do
  L=$(base $split | cut -d' ' -f1); E=$(base $split | cut -d' ' -f2)
  log "STAGE $split m2"
  retry $PY -m src.pipeline --split $split --base $L --method m2 --out ${split}_m2_llama3
  retry $PY -m src.pipeline --split $split --base $E --method m2 --out ${split}_m2_ensemble
  for m in m1k m2k; do  # no new model calls: reuse the filter verdicts and M2 rewrites
    $PY -m src.pipeline --split $split --base $L --method $m --out ${split}_${m}_llama3
    $PY -m src.pipeline --split $split --base $E --method $m --out ${split}_${m}_ensemble
  done
  evalsplit $split "${split}_m1_llama3 ${split}_m2_llama3 ${split}_m1_ensemble ${split}_m2_ensemble"
done
log "EVAL_ALL_DONE"
