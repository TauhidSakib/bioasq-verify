# Claim-level verification of LLM answers for BioASQ: does it make answers more faithful without hurting them?

Md. Tauhidur Rahman Sakib

## 1. Question

LLM answers to biomedical questions can read well and still state things that the evidence does not say.
BioASQ Task B gives, for each question, the gold evidence snippets, so for every sentence of a generated
"ideal" answer we can ask whether the snippets support it. This report tests three simple ways of acting on that
check and asks whether they make answers more supported without lowering ROUGE, the official ideal-answer metric:

- **M1 drop**: remove claims the filter judge does not accept; if none is left, answer
  "The provided evidence does not answer this question."
- **M2 rewrite**: rewrite each rejected claim from the evidence with the generating model; keep the rewrite only if the
  filter judge accepts it.
- **M3 abstain**: for exact answers (yes/no, factoid), sample 4 answers and answer only if enough of them agree.

It also measures how support changes with the amount of evidence in the prompt (B3) and with a three-model
ensemble (B2), the two questions studied by Galat and Molla-Aliod (2025) for ROUGE.

## 2. Data and models

- **BioASQ Task B training sets 15b and 13b.** Test = the {{splits:test.n:int}} questions in 15b that are not in 13b
  ({{splits:test.by_type.yesno:int}} yes/no, {{splits:test.by_type.factoid:int}} factoid, {{splits:test.by_type.list:int}} list,
  {{splits:test.by_type.summary:int}} summary; on average {{splits:test.mean_snippets:.1f}} snippets, {{splits:test.mean_snippet_words:.0f}} words).
  Dev = 200 older questions (50 per type), used for every decision. B3 uses 200 test questions (50 per type).
- **PubMedQA** pqa_labeled, 500 questions, as a second test set (contexts of {{splits:pubmedqa_test.mean_snippet_words:.0f}} words on average).
- **Generators**: qwen2.5:7b, llama3.1:8b, mistral:7b via Ollama, greedy decoding, one prompt (v3) frozen on dev
  before any test run. llama3.1:8b had the best dev ROUGE-SU4 and is used for B3, M3 and PubMedQA.
- **Ensemble (B2)**: majority vote (yes/no, list), Borda count (factoid), and for the ideal answer the medoid of the three
  answers under ROUGE-SU4.

## 3. Measuring support

Claims are the sentences of the ideal answer (≥ 3 words; a leading "Yes,"/"No," is removed). Each claim is judged
against the snippets the model saw. To avoid scoring M1/M2 with the judge that produced them, two judges are used:
a **FILTER judge** inside M1/M2 (Claude Sonnet 5.5) and a separate **EVAL judge** for every reported number
(Claude Haiku 5.5), both with the same short prompt (`prompts/verdict_v1.txt`).

Judges were chosen on {{judge_agreement:n_labelled:int}} dev claims labelled by hand by a group of annotators working together
(one consensus label per claim: {{judge_agreement:label_counts.supported:int}} supported, {{judge_agreement:label_counts.not_supported:int}} not supported,
{{judge_agreement:label_counts.unclear:int}} unclear). Options were compared on one half and reported on the held-out half:

{{TABLE:judge_table}}

The first design (a local LLM quotes the evidence, DeBERTa NLI checks the quote) agreed poorly with the humans
(held-out κ {{judge_agreement:heldout_B.eval.kappa:.3f}}). Local LLM verdicts and NLI over joined snippets reached κ ≈ 0.3. All Claude
options overlap (κ ≈ 0.48–0.65); the EVAL judge is the cheapest with κ ≥ 0.55: Haiku, κ = {{judge_backtest:claim_haiku.all.kappa_ci:ci3}}.
The planned local filter judge, MiniCheck-7B (Tang et al., 2024), could not be run at a usable speed because another
workload was using the same Ollama server.

## 4. Statistics

Every metric has a 95% percentile-bootstrap CI over questions (2,000 resamples). Differences between systems are paired
(same questions) and called significant only if the CI excludes 0. Support rate = supported claims / all claims, pooled
over questions. A fallback answer has no claims; it is counted as not fully supported.

## 5. Results

{{TABLE:main_table|main_test|5.1 BioASQ test}}

{{TABLE:fallback_table|test}}

**M1.** On test, M1 raises the support rate of llama3.1:8b from {{main_test:systems.test_b1_llama3_v3.support_rate:ci3}} to
{{main_test:systems.test_m1_llama3.support_rate:ci3}} and of the ensemble from {{main_test:systems.test_b2_ensemble_v3.support_rate:ci3}} to
{{main_test:systems.test_m1_ensemble.support_rate:ci3}}. ROUGE-SU4 falls by {{main_test:systems.test_m1_llama3.paired_vs_baseline.rouge_su4:diff4}} (llama)
and {{main_test_vs_ens:systems.test_m1_ensemble.paired_vs_baseline.rouge_su4:diff4}} (ensemble). The split above shows where the loss comes from:
on questions where M1 keeps at least one claim, ROUGE-SU4 does not change ({{fallback_analysis_test:test_m1_llama3.non_fallback_dSU4:diff4}}); the
whole loss is the {{fallback_analysis_test:test_m1_llama3.n_fallback:int}} answers (mostly one-claim answers) replaced by the fallback sentence, whose ROUGE-SU4
falls from {{fallback_analysis_test:test_m1_llama3.fallback_baseline_SU4:.3f}} to {{fallback_analysis_test:test_m1_llama3.fallback_m1_SU4:.3f}}. The dev results showed the same pattern before test was scored
(`results/fallback_analysis_dev.json`).

{{TABLE:b3_table}}

**B3.** With more snippets the answers are better supported (1 → 10 snippets: {{b3_test:systems.test_b3_llama3_k1.support_rate.mean:.3f}} →
{{b3_test:systems.test_b3_llama3_k10.support_rate.mean:.3f}}), and longer, while ROUGE-SU4 does not change significantly. A plausible reading (not tested) is that with
fewer snippets the model fills gaps from its own knowledge, which the judge counts as unsupported.

{{TABLE:m3_table}}

**M3.** Agreement between samples is a useful signal for factoid questions: requiring 4/4 agreement raises top-1
accuracy to {{m3_test:by_type.factoid.curve.3.selective_accuracy_ci:ci3}} at {{m3_test:by_type.factoid.curve.3.coverage:pct}} coverage. Yes/no samples nearly always agree,
so the rule rarely abstains there.

{{TABLE:main_table|main_pqa|5.2 PubMedQA}}

**PubMedQA.** Support is much lower than on BioASQ ({{main_pqa:systems.pqa_b1_llama3_v3.support_rate.mean:.3f}}), and M1 empties
{{main_pqa:systems.pqa_m1_llama3.fallback_rate.mean:pct}} of answers. A likely reason, not tested here, is that PubMedQA contexts omit the abstract's
conclusion, so a model that answers the question states a conclusion the context does not contain.

## 6. Error analysis

Of {{error_analysis:n:int}} test claims rejected by the EVAL judge (seeded sample), an LLM (Claude Sonnet 5.5) assigned:
overclaim {{error_analysis:counts.overclaim:int}}, changed fact {{error_analysis:counts.changed_fact:int}}, extra detail {{error_analysis:counts.extra_detail:int}},
reversed {{error_analysis:counts.reversed:int}}, background knowledge {{error_analysis:counts.background_knowledge:int}}, other {{error_analysis:counts.other:int}},
and actually supported {{error_analysis:counts.actually_supported:int}}. These categories were not checked by hand. The most common real error is
stating a hedged or partial finding as certain; about a third of rejections may be judge errors, so the EVAL judge is strict.

## 7. Limitations

- Support is measured by an LLM judge (κ ≈ 0.57 with humans). Both judges are Claude models with the same prompt, so they are
  not independent. Results are comparisons between systems under one judge, not absolute faithfulness.
- 200 human labels with only {{judge_agreement:label_counts.not_supported:int}} "not supported": judge choice is uncertain (wide κ CIs).
- Our own ROUGE implementation, not the official BioASQ scorer.
- Compute cuts: B3 on 200 questions, M3 with one seed set, PubMedQA for llama only.
- Gold snippets only (no retrieval), 7–8B models only.
- Claude usage: ${{costs:total_usd_list_price:.2f}} at list price (via a subscription), logged per call.

## 8. Conclusion

Checking claims against the evidence and dropping the unsupported ones makes BioASQ answers measurably better supported,
and costs no ROUGE on answers that keep at least one claim. The ROUGE cost of M1 is entirely the answers it empties.
For such questions the choice is between an answer the evidence does not support and no answer, and ROUGE rewards the
former. More evidence in the prompt is the simplest way to raise support without any loss.

## References

- Galat, D. and Molla-Aliod, D. (2025). LLM Ensemble for RAG: Role of Context Length in Zero-Shot Question Answering for BioASQ Challenge. CLEF 2025, CEUR-WS. arXiv:2509.08596.
- Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W. and Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. EMNLP 2019.
- Krithara, A., Nentidis, A., Bougiatiotis, K. and Paliouras, G. (2023). BioASQ-QA: A manually curated corpus for Biomedical Question Answering. Scientific Data 10:170.
- Tang, L., Laban, P. and Durrett, G. (2024). MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. EMNLP 2024.
- Tsatsaronis, G. et al. (2015). An overview of the BIOASQ large-scale biomedical semantic indexing and question answering competition. BMC Bioinformatics 16:138.
