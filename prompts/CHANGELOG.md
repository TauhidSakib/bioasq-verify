# Prompt changelog

All tuning is on the **dev** split only. Test runs are logged at the bottom with the prompt they used.

| Version | Date | Change | Reason (dev evidence) |
|---|---|---|---|
| answer_v1 | 2026-12-22 | First version. | – |
| answer_v2 | 2026-12-22 | Added: "Write the answer as plain prose: do not mention snippet numbers or the word 'snippet'." | Smoke test (20 dev qs, qwen2.5:7b): answers cited "Evidence snippet [8]", which gold answers never do. |
| answer_v3 | 2026-12-22 | Snippets shown as unnumbered bullets ("- text") instead of "[n] text"; "numbered" removed from instruction. | Dev (200 qs): v2 vs v1 ROUGE-SU4 diff -0.005 [95% CI -0.017, 0.006], not significant; but answers still cited snippets (qwen 20/200, mistral 34/200, llama 9/200), sometimes listing 30 numbers. |

**v3 dev check (200 qs, paired vs v2):** qwen ROUGE-SU4 -0.005 [-0.015, 0.007], not significant. Snippet mentions v2 -> v3: qwen 20 -> 11, llama 9 -> 3, mistral 34 -> 21.

**FROZEN: answer_v3** (2026-12-22) for all test runs. Also added `max_tokens: 1024` and request retries after one dev call (llama, v3) hung for 900 s; longest dev output before the cap was 664 tokens.

| quote_v1 | 2026-12-22 | Judge quote prompt, first version. | – |
| rewrite_v1 | 2026-12-22 | M2 rewrite prompt, first version. | – |

## Test runs
| When | Run | Prompt | Note |
|---|---|---|---|
| 2026-12-23 | test_b1_{qwen,llama,mistral}_v3 (generation only) | answer_v3 (frozen) | Generated after v3 freeze; test scores not inspected until judge settings are frozen on dev. |

## Judge choice (2026-12-26, dev labels only)
- quote+NLI (quote_v1 + DeBERTa) agreed poorly with the 200 hand labels: kappa 0.13 on held-out half B (`results/judge_agreement.json`).
- Tried on the same labels: local LLM verdicts (gemma2:9b, qwen2.5:7b), NLI on top-5 snippets, Claude Opus/Sonnet/Haiku 5.5 per claim and batched per answer (`results/judge_experiments.json`, `results/judge_backtest.json`).
- All Claude configs' kappa 95% bootstrap CIs overlap (0.48–0.65 point estimates). **EVAL judge frozen: claude-haiku-5-5, per claim, prompts/verdict_v1.txt, effort low**: cheapest config with kappa(all) >= 0.55. This rule was set after seeing all dev numbers (dev only; no test data used).
- **FILTER judge (inside M1/M2), 2026-12-27: claude-sonnet-5-5, per claim, verdict_v1, effort low** (dev kappa all 0.634 [0.414, 0.807], `results/judge_backtest.json`). Different model from the EVAL judge, but the same prompt and model family, so the two judges are not fully independent; stated as a limitation.
  Planned instead: Bespoke-MiniCheck-7B (local, free). Its dev back-test stopped at 170/200 claims because another workload on the machine was using the same Ollama server, so it could not be run at a usable speed.
- Eval caches: `judge_bt_claim_haiku` (dev labels), `judge_claude_test`, `judge_claude_b3` are the same EVAL config and are merged into `judge_claude_eval`.

## M1k and M2 (2026-12-27, decided on dev before any test run of them)
- **M1k** = M1, but when every claim of an answer is rejected the original answer is kept (flagged) instead of the fallback sentence. Motivated by the M1 fallback analysis. Rule set before looking: run on test if on dev the ROUGE-SU4 change is not significant and unsupported claims per answer fall significantly. Dev: llama dSU4 +0.0013 [-0.0002, +0.0032], dUnsup -0.025 [-0.050, -0.005]; ensemble dSU4 +0.0030 [-0.0013, +0.0092], dUnsup -0.030 [-0.055, -0.010] → run on test once.
- **M2** dev (rewrites by the generating model, prompts/rewrite_v1.txt, unchanged): llama dSU4 -0.0000 [-0.0064, +0.0069], dUnsup -0.085 [-0.125, -0.050]. Run on test once with no changes.
- From M2 on, Ollama calls go to a second Ollama server on port 11435 (same version 0.40.18, same model files): the default server was saturated by another workload on the machine.
- ROUGE-1.5.5-style scores (rouge-metric 1.0.1, defaults: average over references, no stemming) added next to our own ROUGE for every system; no system or setting was changed because of them.

## Changes made AFTER the test runs above (2026-12-28) — read these results as post-hoc
- **M2k** = M2, but when no claim and no rewrite survives, the original answer is kept (flagged) instead of the fallback sentence. It is the M1k rule applied to M2. **It was defined after the test results of M1, M1k and M2 had been seen**, so its test numbers are not a clean held-out result. It reuses the cached M2 rewrites and FILTER verdicts (no new model calls, nothing tuned). Dev: llama dSU4 +0.0037 [-0.0008, +0.0091], dUnsup -0.070 [-0.105, -0.040]; ensemble (vs ensemble) dSU4 +0.0017 [-0.0044, +0.0080], dUnsup -0.050 [-0.085, -0.020].
- **Open judge** (src/open_judge.py): DeBERTa-v3-large NLI fine-tuned on EVAL-judge (Haiku) verdicts for claims of 600 new training questions (`splits/jtrain.txt`: older BioASQ questions, disjoint from dev and test; answers by llama3.1:8b, prompt answer_v3; a planned qwen2.5:7b pass was skipped for time) plus EVAL-labelled dev claims from dev questions that have no human-labelled claim. Threshold chosen on human-label half A, reported on half B. Used only to re-score already-finished systems (robustness check); it changes no system.
- **Robustness** (src/robustness.py): per-type breakdown and Holm-Bonferroni over the 16 primary test comparisons. Analysis only.

## Pre-registered confirmation of M2k (written 2026-12-28, BEFORE any of these runs; see the git timestamp)
M2k was defined after the test results were seen, so it is checked again on data that played no part in any decision:
- **jtrain**: 600 older BioASQ questions (150 per type), disjoint from dev and test, never used for any method or
  prompt choice (their claims also train the open judge, which is not used in M1/M2/M2k or to score jtrain).
- **PubMedQA** (500 questions): M1 was run there before; M2 and M2k were not.
Generator llama3.1:8b, prompt answer_v3, rewrite_v1, FILTER Sonnet, EVAL Haiku: all unchanged. Baseline = llama B1.
Predictions (paired bootstrap, 95% CI over questions, our ROUGE-SU4 and the ROUGE-1.5.5-style SU4):
- **P1** M2k lowers unsupported claims per answer: CI entirely below 0.
- **P2** M2k does not significantly lower ROUGE-SU4: CI upper bound ≥ 0, for both ROUGE scorers.
- **P3** (replication) M1 lowers ROUGE-SU4 significantly on jtrain.
All outcomes are reported whatever they are; nothing is re-run or tuned after seeing them.
**Outcome (2026-12-28, after the runs; nothing re-run or changed):** jtrain: P1 holds, P2 holds (both scorers),
P3 holds. PubMedQA: P1 holds, **P2 fails** (M2k ROUGE-SU4 −0.0051 [−0.0072, −0.0030], same with the 1.5.5-style
scorer). Numbers: `results/confirm_jtrain.json`, `results/confirm_pqa.json`. One Haiku call (a jtrain claim) was
refused by the model's safety layer; such calls are recorded as verdict "refused" and counted as not supported
(`src/claude_judge.py`; count in `results/costs.json`).
**Open judge outcome (2026-12-28):** human-label kappa A 0.386, B 0.130 (threshold 0.5 chosen on A); not used for
re-scoring. Training settings that had to change to run at all: float32 (float16 gave NaN losses), batch 1 x 16
accumulation, top half of the encoder trained, max length 384 (GPU memory shared with another workload).
