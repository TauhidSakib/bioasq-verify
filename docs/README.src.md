# bioasq-verify

**Does checking each claim of an LLM-written biomedical answer against its evidence make the answer
more faithful without making it worse?**

This repo generates BioASQ Task B answers with three small open models (7–8B, run locally with Ollama),
splits each "ideal" answer into claims, checks every claim against the gold evidence snippets, and then
**drops** unsupported claims (M1), **rewrites** them from the evidence (M2), or **abstains** on exact
answers when samples disagree (M3). It also asks how this interacts with how much evidence the model
sees (B3) and with a three-model ensemble (B2).

All numbers below are printed by code from `results/` (`make report`); nothing is typed by hand.

**Paper-style draft (PDF, 7 pages): [paper/bioasq-verify-draft.pdf](paper/bioasq-verify-draft.pdf)**
(not peer reviewed; LaTeX source in `paper/`, every number filled in from `results/` by `make paper`).

**Use it:**
- **Results explorer** (in the browser, nothing to install): **https://tauhidsakib.github.io/bioasq-verify/**. Pick a
  dataset, question type and measure; the effect plot and tables update. The values come from `results/` with the
  paper's bootstrap (`scripts/build_site.py`), and no BioASQ text is published.
- **Live check** (on your machine): `make setup && make app`, then open http://127.0.0.1:8790/#/check. Paste a question
  and evidence snippets (and, if you like, an answer to check). A local model writes an answer, Claude judges each
  sentence, and the page shows the M1 and M2k versions side by side. Needs Ollama (`ollama pull llama3.1:8b`) and a
  signed-in Claude Code CLI. The server listens on 127.0.0.1 only.

| Results explorer | Live check |
|---|---|
| ![Results explorer](figures/ui_explorer.png) | ![Live check](figures/ui_check.png) |

![Pipeline](figures/fig0_pipeline.png)

## Main findings (BioASQ test: {{splits:test.n:int}} questions that are new in 15b, unseen during development)

**Short answer to the research question:** checking claims raises the support rate in every setting. Whether ROUGE
also drops depends on what is done with the rejected claims: **dropping** them costs ROUGE, **rewriting** them from the
evidence mostly does not, and **rewriting while keeping the original when nothing survives** (M2k) gives no significant
ROUGE change on BioASQ. M2k was defined after the test results of M1/M2 had been seen, so it was then checked
again with a **pre-registered prediction** on 1,100 fresh questions (finding 4): confirmed on BioASQ, not on PubMedQA.

1. **Dropping unsupported claims (M1) raises support but costs ROUGE.** llama3.1:8b: support
   {{main_test:systems.test_b1_llama3_v3.support_rate:ci3}} → {{main_test:systems.test_m1_llama3.support_rate:ci3}};
   unsupported claims per answer {{main_test:systems.test_m1_llama3.paired_vs_baseline.n_unsup:diff3}}; ROUGE-SU4
   {{main_test:systems.test_m1_llama3.paired_vs_baseline.rouge_su4:diff4}}. **All of the ROUGE drop comes from answers M1 empties**:
   in {{fallback_analysis_test:test_m1_llama3.n_fallback:int}} of {{fallback_analysis_test:test_m1_llama3.n:int}} answers every claim was
   rejected and the answer became the fallback sentence ("The provided evidence does not answer this question.");
   on the other questions ROUGE-SU4 is unchanged ({{fallback_analysis_test:test_m1_llama3.non_fallback_dSU4:diff4}}).
2. **Rewriting rejected claims from the evidence (M2) keeps most of the gain at a much smaller ROUGE cost.** llama:
   support {{main_test:systems.test_m2_llama3.support_rate:ci3}}, unsupported per answer
   {{main_test:systems.test_m2_llama3.paired_vs_baseline.n_unsup:diff3}}, ROUGE-SU4 {{main_test:systems.test_m2_llama3.paired_vs_baseline.rouge_su4:diff4}},
   fallback answers {{main_test:systems.test_m2_llama3.fallback_rate.mean:pct}} (M1: {{main_test:systems.test_m1_llama3.fallback_rate.mean:pct}}).
   The ROUGE cost is small but not zero: it is significant for the ensemble ({{main_test_vs_ens:systems.test_m2_ensemble.paired_vs_baseline.rouge_su4:diff4}})
   and, with the ROUGE-1.5.5-style scorer, for llama too ({{main_test:systems.test_m2_llama3.paired_vs_baseline.r155_su4_f:diff4}}).
3. **Keeping the original answer when nothing survives (M2k) removes the ROUGE cost.** llama: support
   {{main_test:systems.test_m2k_llama3.support_rate:ci3}}, unsupported per answer {{main_test:systems.test_m2k_llama3.paired_vs_baseline.n_unsup:diff3}},
   ROUGE-SU4 {{main_test:systems.test_m2k_llama3.paired_vs_baseline.rouge_su4:diff4}}. Ensemble: support
   {{main_test_vs_ens:systems.test_b2_ensemble_v3.support_rate:ci3}} → {{main_test_vs_ens:systems.test_m2k_ensemble.support_rate:ci3}},
   unsupported per answer {{main_test_vs_ens:systems.test_m2k_ensemble.paired_vs_baseline.n_unsup:diff3}},
   ROUGE-SU4 {{main_test_vs_ens:systems.test_m2k_ensemble.paired_vs_baseline.rouge_su4:diff4}}. With the ROUGE-1.5.5-style scorer M2k is
   also not significant (llama {{main_test:systems.test_m2k_llama3.paired_vs_baseline.r155_su4_f:diff4}}, ensemble
   {{main_test_vs_ens:systems.test_m2k_ensemble.paired_vs_baseline.r155_su4_f:diff4}}). The price: answers the filter could not fix stay in
   the output unchanged, marked `flag_unverified` in the output records.
   After Holm correction over all {{robustness_test:holm_summary.tests:int}} primary test comparisons, {{robustness_test:holm_summary.rejected:int}} remain
   significant, including every reduction in unsupported claims.
4. **Pre-registered check of M2k on fresh data.** The prediction (fewer unsupported claims, no significant ROUGE-SU4
   drop) was committed to `prompts/CHANGELOG.md` before running M2k on 600 older BioASQ questions never used for any
   decision ("jtrain") and on PubMedQA. **BioASQ: confirmed** — unsupported per answer
   {{confirm_jtrain:systems.jtrain_m2k_llama3.paired_vs_baseline.n_unsup:diff3}}, ROUGE-SU4
   {{confirm_jtrain:systems.jtrain_m2k_llama3.paired_vs_baseline.rouge_su4:diff4}} (1.5.5-style {{confirm_jtrain:systems.jtrain_m2k_llama3.paired_vs_baseline.r155_su4_f:diff4}}).
   **PubMedQA: half confirmed** — unsupported per answer {{confirm_pqa:systems.pqa_m2k_llama3.paired_vs_baseline.n_unsup:diff3}}, but ROUGE-SU4
   drops a little and significantly ({{confirm_pqa:systems.pqa_m2k_llama3.paired_vs_baseline.rouge_su4:diff4}}). On PubMedQA many more claims are
   rejected (baseline support {{confirm_pqa:systems.pqa_b1_llama3_v3.support_rate:ci3}}), so more of each answer is rewritten (likely reason; not tested).
5. **More evidence in the prompt means more supported claims** (B3, test subset of 200): support rises from
   {{b3_test:systems.test_b3_llama3_k1.support_rate:ci3}} with 1 snippet to {{b3_test:systems.test_b3_llama3_k10.support_rate:ci3}}
   with 10, while ROUGE-SU4 stays flat ({{b3_test:systems.test_b3_llama3_k1.rouge_su4.mean:.3f}} → {{b3_test:systems.test_b3_llama3_k10.rouge_su4.mean:.3f}}; all
   paired differences vs k=5 not significant).
6. **The ensemble (B2) gives the best ROUGE** (SU4 {{main_test:systems.test_b2_ensemble_v3.rouge_su4:ci4}}, vs llama
   {{main_test:systems.test_b2_ensemble_v3.paired_vs_baseline.rouge_su4:diff4}}) but not a higher support rate than the best single model.
7. **Abstention (M3) helps factoid questions only**: answering only when all 4 samples agree raises factoid
   top-1 accuracy from {{m3_test:by_type.factoid.curve.0.selective_accuracy_ci:ci3}} to {{m3_test:by_type.factoid.curve.3.selective_accuracy_ci:ci3}},
   at {{m3_test:by_type.factoid.curve.3.coverage:pct}} coverage. For yes/no the samples almost always agree, so abstention changes little.
8. **On PubMedQA** (500 questions) M1 moves support from {{main_pqa:systems.pqa_b1_llama3_v3.support_rate:ci3}} to
   {{main_pqa:systems.pqa_m1_llama3.support_rate:ci3}}, but empties {{main_pqa:systems.pqa_m1_llama3.fallback_rate.mean:pct}} of answers
   (a likely reason: PubMedQA contexts leave out each abstract's conclusion, so answers often state a conclusion the context does not contain; not tested).

![Support vs ROUGE](figures/fig1_support_vs_rouge_test.png)

*Each point is one system on the 619 test questions. The ROUGE CIs are wide because questions differ a lot;
the paired differences above (same questions, two systems) are much tighter.*

![Paired effects](figures/fig4_paired_effects.png)

![Pre-registered check](figures/fig5_preregistered.png)

![By question type](figures/fig7_by_type.png)

## How support is measured (and how much to trust it)

A claim is a sentence of the ideal answer (leading "Yes,"/"No," removed; claims under 3 words skipped).
Two **different** judges are used, so M1/M2 are not scored by the judge that filtered them:

- **FILTER judge** (inside M1/M2): Claude Sonnet 5.5, one call per claim, prompt `prompts/verdict_v1.txt`.
- **EVAL judge** (all reported support numbers): Claude Haiku 5.5, same prompt, one call per claim.

Both were chosen on **{{judge_agreement:n_labelled:int}} dev claims labelled by hand** ({{judge_agreement:label_counts.supported:int}} supported,
{{judge_agreement:label_counts.not_supported:int}} not supported, {{judge_agreement:label_counts.unclear:int}} unclear) by a group of human annotators
working together, without AI help; one consensus label per claim, so inter-annotator agreement was not measured.
Options were compared on one half of the labels and reported on the other (held-out) half:

{{TABLE:judge_table}}

![Judge agreement](figures/fig6_judges.png)

The EVAL judge agrees with the human labels at κ = {{judge_backtest:claim_haiku.all.kappa_ci:ci3}}
(held-out half: {{judge_backtest:claim_haiku.B.kappa:.3f}}). All Claude options have overlapping CIs; Haiku was taken as the cheapest
with κ ≥ 0.55 (rule written after seeing the dev numbers; recorded in `prompts/CHANGELOG.md`). The judge leans strict:
in the error analysis below, a second model judged {{error_analysis:counts.actually_supported:int}} of {{error_analysis:n:int}} rejected claims to be supported after all.
Read support rates as **relative** comparisons between systems under one fixed judge, not as absolute truth.

## Full results

{{TABLE:main_table|main_test|Main results, BioASQ test}}

{{TABLE:fallback_table|test}}

{{TABLE:b3_table}}

{{TABLE:m3_table}}

{{TABLE:main_table|main_test_vs_ens|M1/M2 on the ensemble, paired against the ensemble}}

{{TABLE:robustness_table}}

{{TABLE:confirm_table}}

{{TABLE:main_table|main_pqa|PubMedQA (pqa_labeled, 500 questions), llama3.1:8b}}

## Error analysis

{{error_analysis:n:int}} claims rejected by the EVAL judge (test, llama3.1:8b, seeded sample from {{error_analysis:n_pool:int}}) were
put in categories by Claude Sonnet 5.5 (`prompts/error_cat_v1.txt`; **not checked by hand**):
overclaim (hedged finding stated as certain) {{error_analysis:counts.overclaim:int}}, changed number/entity {{error_analysis:counts.changed_fact:int}},
extra detail not in the evidence {{error_analysis:counts.extra_detail:int}}, reversed meaning {{error_analysis:counts.reversed:int}},
background knowledge {{error_analysis:counts.background_knowledge:int}}, other {{error_analysis:counts.other:int}}, and
**actually supported (judge error) {{error_analysis:counts.actually_supported:int}}**.

## What did not work

- **Verbatim quote + NLI as the support judge.** The first judge asked a local LLM to quote the supporting text
  and checked it with DeBERTa-v3 NLI. It agreed with the human labels at κ = {{judge_agreement:heldout_B.eval.kappa:.3f}}
  on the held-out half: NLI rejected many claims that humans marked supported (paraphrase, several snippets needed).
  Local LLM verdicts (gemma2:9b, qwen2.5:7b) and NLI over joined snippets were better but still κ ≤ 0.31. This is
  why the final judges are Claude models, which costs money (below) and means the judges are not local or open.
- **A local filter judge.** The plan was Bespoke-MiniCheck-7B (free, local). Its dev back-test stopped at 170/200 claims
  because another workload on the same machine was using the Ollama server, so it could not be run at a usable speed.
  The smaller MiniCheck-Flan-T5-Large (run on CPU) finished but agreed poorly with the human labels:
  κ = {{judge_backtest:minicheck_t5.B.kappa:.3f}} on the held-out half, {{judge_backtest:minicheck_t5.all.kappa:.3f}} overall.
  A cascade (MiniCheck accepts confident claims, Claude Haiku checks the rest) sent only
  {{judge_backtest:cascade_mc_t5>claim_haiku.cost.escalated_share:pct}} of claims to Claude, but lowered κ to {{judge_backtest:cascade_mc_t5>claim_haiku.all.kappa:.3f}}
  (Haiku alone: {{judge_backtest:claim_haiku.all.kappa:.3f}}), so it was not used.
- **A free open judge distilled from the EVAL judge.** DeBERTa-v3-large NLI fine-tuned on {{open_judge_train:n_train:int}} claims labelled by
  Claude Haiku (600 fresh BioASQ questions plus dev questions with no human labels; `src/open_judge.py`). It agreed with
  Haiku on its validation claims at best κ = {{open_judge_train:log.0.val_best_kappa_vs_eval_judge:.3f}}, but with the human labels only at
  κ = {{judge_backtest:open_deberta_distilled.B.kappa:.3f}} on the held-out half ({{judge_backtest:open_deberta_distilled.all.kappa:.3f}} overall), no better than the earlier local
  options. So it was not used to re-score the systems, and the results still depend on a Claude judge.
- **Numbered snippets in the prompt.** Prompt v1 numbered the snippets; the models then wrote "Evidence snippet [3]"
  into answers. v2/v3 fixed this; neither change moved dev ROUGE significantly (`prompts/CHANGELOG.md`).
- **The fallback sentence** costs ROUGE on every answer M1 empties (finding 1). Keeping the original instead (M1k) keeps
  ROUGE but also keeps most unsupported claims: llama unsupported per answer changes by only
  {{main_test:systems.test_m1k_llama3.paired_vs_baseline.n_unsup:diff3}} (M1: {{main_test:systems.test_m1_llama3.paired_vs_baseline.n_unsup:diff3}}).

## Setup and reproduction

```bash
make setup        # Python 3.12 venv with pinned requirements (uv)
# get BioASQ (manual, free registration): see scripts/get_data.md
make data         # splits (IDs only) + PubMedQA from Hugging Face
make run          # generation with Ollama: qwen2.5:7b, llama3.1:8b, mistral:7b (cached in outputs/)
make eval         # M1/M2, support judging, scoring  (scripts/eval_all.sh)
make report       # results/tables.md, figures/, README.md, REPORT.md
make open-judge   # optional: train + back-test the distilled open judge (did not work well; see above)
make paper        # paper/bioasq-verify-draft.pdf (needs pdflatex, e.g. TinyTeX)
make app          # results explorer + live check at http://127.0.0.1:8790 (Ollama + Claude Code CLI)
make test         # unit tests (also run by GitHub Actions)
```

- **Data split.** Test = the {{splits:test.n:int}} questions present in BioASQ training 15b but not in 13b (a time split); dev = 200
  older questions, 50 per type, used for every choice (prompts, ensemble rule, judges). The test runs were generated once
  with the frozen prompt v3; `prompts/CHANGELOG.md` records what was decided when.
- **Retrieval.** Gold snippets are used (Phase-B style); B3 ranks them with BM25 and keeps the top k.
- **Generation.** Greedy (temperature 0, seed 13) for B1/B2/M1/M2. M3 uses 4 samples at temperature 0.7.
- **Statistics.** 95% percentile-bootstrap CIs over questions (2,000 resamples); paired bootstrap for differences;
  "not significant" whenever the CI includes 0.
- **ROUGE.** Two scorers: our own (ROUGE-2 and ROUGE-SU4 F1, max over reference answers) and a ROUGE-1.5.5-style
  scorer (`rouge-metric` 1.0.1, average over references, no stemming). The script BioASQ uses for ideal answers is not
  public (its evaluation code says ideal answers are scored by a separate ROUGE script plus manual assessment), so
  absolute values are not comparable with BioASQ leaderboards; paired differences between our systems are the result.
- **Refusals.** Claude's safety layer refused {{costs:refused_claims:int}} of {{costs:judged_claims_unique:,}} judge calls; a refused claim counts as not supported.
- **Cost.** Claude was called through the local Claude Code CLI on a subscription; the CLI reports a list price per call,
  logged in `outputs/` and summed in `results/costs.json`: **${{costs:total_usd_list_price:.2f}}** in total for all back-tests,
  judging and error analysis. Local models cost nothing beyond electricity.
- **Data is not in this repo.** BioASQ cannot be redistributed: `data/` and anything containing snippets are git-ignored.

## Scope and limitations

- **M2k is post hoc.** It was defined after the test numbers of M1, M1k and M2 had been seen (logged in
  `prompts/CHANGELOG.md`). It adds no new model calls and has no tuned setting (it is the M1k rule applied to M2), but its
  test numbers are not a clean held-out result. The pre-registered check (finding 4) confirmed it on fresh BioASQ
  questions but not fully on PubMedQA; those jtrain questions are older (in 13b) than the test questions.
- Cuts made for compute (agreed before the test runs): B3 on a 200-question test subset; M3 with one seed set of 4
  samples (planned: 3 sets); PubMedQA only for the main llama rows.
- Both judges are Claude models with the same prompt, so they are not independent; a Claude-specific bias would
  affect the filter and the measurement in the same direction.
- The FILTER judge catches fewer unsupported claims than the EVAL judge (unsupported recall {{judge_backtest:claim_sonnet.all.unsup_recall:.3f}} vs {{judge_backtest:claim_haiku.all.unsup_recall:.3f}} on the labels).
- Human labels: 200 claims, one consensus label each; the support judge choice rests on {{judge_agreement:label_counts.not_supported:int}} "not supported" labels.
- Only 7–8B models, only gold snippets (no document retrieval), only English.

## Related work

- D. Galat and D. Molla-Aliod (2025). *LLM Ensemble for RAG: Role of Context Length in Zero-Shot Question Answering for
  BioASQ Challenge.* CLEF 2025 (CEUR-WS). arXiv:2509.08596. B2 and B3 follow its questions.
- G. Tsatsaronis et al. (2015). *An overview of the BIOASQ large-scale biomedical semantic indexing and question answering
  competition.* BMC Bioinformatics 16:138.
- A. Krithara, A. Nentidis, K. Bougiatiotis and G. Paliouras (2023). *BioASQ-QA: A manually curated corpus for Biomedical
  Question Answering.* Scientific Data 10:170.
- Q. Jin, B. Dhingra, Z. Liu, W. W. Cohen and X. Lu (2019). *PubMedQA: A Dataset for Biomedical Research Question
  Answering.* EMNLP 2019.
- L. Tang, P. Laban and G. Durrett (2024). *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.* EMNLP 2024.

## License

Code: MIT. BioASQ and PubMedQA data keep their own licenses and are not included.
