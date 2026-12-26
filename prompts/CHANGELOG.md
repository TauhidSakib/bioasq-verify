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
