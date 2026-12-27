"""All README/REPORT numbers, printed from results/*.json into results/tables.md (nothing typed by hand)."""
from __future__ import annotations

import json

from .data_load import ROOT
from .figures import label


def _load(name):
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ci(d, nd=3, pct=False):
    if not d:
        return "–"
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.{nd}f}")
    return f"{f(d['mean'])} [{f(d['lo'])}, {f(d['hi'])}]"


def diff(d, nd=4):
    if not d:
        return "–"
    sig = "" if d["significant"] else " (n.s.)"
    return f"{d['mean']:+.{nd}f} [{d['lo']:+.{nd}f}, {d['hi']:+.{nd}f}]{sig}"


def main_table(name, title):
    d = _load(name)
    if not d:
        return []
    out = [f"### {title}", "",
           f"Baseline for paired differences: `{d['baseline']}`. Support judge: {d['judge'].get('model', d['judge']['kind'])} "
           f"(see judge section). 95% bootstrap CIs over questions; n.s. = CI includes 0.", "",
           "| System | n | Support rate | Fully supported % | Unsupported claims / answer | Fallback % | "
           "ROUGE-2 | ROUGE-SU4 | ROUGE-SU4 (1.5.5-style) | Words | ΔSU4 vs baseline | Δ SU4 1.5.5-style | ΔUnsupported / answer |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run, s in d["systems"].items():
        p = s.get("paired_vs_baseline", {})
        out.append(f"| {label(run)} | {s['n']} | {ci(s['support_rate'])} | {ci(s['fully_sup'], pct=True)} | "
                   f"{ci(s['unsup_per_q'], 2)} | {100 * s['fallback_rate']['mean']:.1f} | {s['rouge2']['mean']:.4f} | "
                   f"{ci(s['rouge_su4'], 4)} | {ci(s.get('r155_su4_f'), 4)} | {s['words']['mean']:.1f} | "
                   f"{diff(p.get('rouge_su4'))} | {diff(p.get('r155_su4_f'))} | {diff(p.get('n_unsup'), 3)} |")
    out += ["", "Exact answers (unchanged by M1/M2, which edit only the ideal answer):", "",
            "| System | Yes/no acc | Yes/no macro-F1 | Factoid strict | Factoid MRR | List F1 |", "|---|---|---|---|---|---|"]
    for run, s in d["systems"].items():
        if run.split("_")[1] in ("m1", "m1k", "m2", "m2k"):
            continue
        out.append(f"| {label(run)} | {ci(s.get('yesno_acc'))} | {ci(s.get('yesno_macro_f1'))} | "
                   f"{ci(s.get('factoid_strict'))} | {ci(s.get('factoid_rr'))} | {ci(s.get('list_f1'))} |")
    cost = sum(s.get("eval_judge_cost_usd", 0) for s in d["systems"].values())
    out += ["", f"Logged list-price cost of EVAL-judge calls for these systems' claims: ${cost:.2f} "
                f"(shared claims counted once per system).", ""]
    return out


def fallback_table(split="test"):
    d = _load(f"fallback_analysis_{split}")
    if not d:
        return []
    out = [f"### Where M1's ROUGE change comes from ({split})", "",
           "| System | Fallback answers | ΔSU4 on non-fallback questions | SU4 of fallback questions: baseline → M1 | "
           "Baseline claims / unsupported on those questions |", "|---|---|---|---|---|"]
    for m, r in d.items():
        out.append(f"| {label(m)} | {r['n_fallback']}/{r['n']} | {diff(r['non_fallback_dSU4'])} | "
                   f"{r['fallback_baseline_SU4']:.3f} → {r['fallback_m1_SU4']:.3f} | "
                   f"{r['fallback_baseline_claims']:.2f} / {r['fallback_baseline_unsup']:.2f} |")
    return out + [""]


def b3_table():
    d = _load("b3_test")
    if not d:
        return []
    out = ["### B3: context length (llama3.1:8b, test subset)", "",
           "| Snippets | n | Support rate | Unsupported / answer | ROUGE-SU4 | Words | ΔSU4 vs k=5 | ΔUnsupported vs k=5 |",
           "|---|---|---|---|---|---|---|---|"]
    for run, s in d["systems"].items():
        k = run.rsplit("_k", 1)[1] if "_k" in run else "all gold"
        p = s.get("paired_vs_baseline", {})
        out.append(f"| {k} | {s['n']} | {ci(s['support_rate'])} | {ci(s['unsup_per_q'], 2)} | {ci(s['rouge_su4'], 4)} | "
                   f"{s['words']['mean']:.1f} | {diff(p.get('rouge_su4'))} | {diff(p.get('n_unsup'), 3)} |")
    return out + [""]


def m3_table():
    d = _load("m3_test")
    if not d:
        return []
    out = ["### M3: abstention by sample agreement (test, llama3.1:8b, 4 samples at T=0.7, one seed set)", "",
           "| Type | n | Greedy acc | Min agreement | Coverage | Selective accuracy |", "|---|---|---|---|---|---|"]
    for t, v in d["by_type"].items():
        for c in v["curve"]:
            out.append(f"| {t} | {v['n']} | {ci(v['greedy_accuracy'])} | ≥{c['min_agreement']}/4 | "
                       f"{c['coverage']:.3f} | {ci(c['selective_accuracy_ci'])} |")
    return out + [""]


def judge_table():
    bt, ag = _load("judge_backtest"), _load("judge_agreement")
    out = ["### Support-judge validation (200 hand-labelled dev claims; choose on half A, report half B)", "",
           "| Judge | κ half A | κ half B (held out) | κ all | Accuracy | Unsupported recall | $ / claim (list) | s / claim |",
           "|---|---|---|---|---|---|---|---|"]
    if ag:
        b, a, c = ag["heldout_B"]["eval"], ag["chosen"], ag["all_clear"]["eval"]
        out.append(f"| first judge: verbatim quote + DeBERTa NLI ({a['variant']}@{a['thr']}) | – | {b['kappa']:.3f} | "
                   f"{c['kappa']:.3f} | {c['accuracy']:.3f} | {c['unsup_recall']:.3f} | 0 | – |")
    names = {"A_verdict_gemma2:9b": "local gemma2:9b verdict", "A_verdict_qwen2.5:7b": "local qwen2.5:7b verdict",
             "B_nli_top5concat@0.5": "DeBERTa NLI on top-5 snippets joined (thr 0.5)"}
    for n, r in (_load("judge_experiments") or {}).items():
        if n in names:
            out.append(f"| {names[n]} | {r['A']['kappa']:.3f} | {r['B']['kappa']:.3f} | {r['all']['kappa']:.3f} | "
                       f"{r['all']['accuracy']:.3f} | {r['all']['unsup_recall']:.3f} | 0 | – |")
    pretty = {"claim": "per claim", "batch": "one call per answer"}
    local = {"minicheck_t5": "MiniCheck-Flan-T5-Large (local, thr {threshold})",
             "cascade_mc_t5>claim_haiku": "cascade: MiniCheck-T5 accepts if p ≥ {threshold_accept}, else Claude Haiku",
             "open_deberta_distilled": "**open judge: DeBERTa-v3-large distilled from the EVAL judge (Haiku)** (local, thr {thr})"}
    for n, r in (bt or {}).items():
        if not isinstance(r, dict) or "B" not in r:
            continue
        if n in local:
            cost = r.get("cost", {})
            kall = r.get("kappa_ci") or r["all"].get("kappa_ci")
            kall_s = (f"{r['all']['kappa']:.3f} [{kall[0]:.3f}, {kall[1]:.3f}]" if isinstance(kall, list)
                      else ci(kall) if kall else format(r["all"]["kappa"], ".3f"))
            sec = cost.get("sec_per_claim")
            out.append(f"| {local[n].format(**r)} | {r['A']['kappa']:.3f} | {r['B']['kappa']:.3f} | {kall_s} | "
                       f"{r['all']['accuracy']:.3f} | {r['all']['unsup_recall']:.3f} | "
                       f"{cost.get('usd_per_claim', 0):.4f} | {format(sec, '.2f') if sec else '–'} |")
            continue
        cost = r.get("cost", {})
        kall = r["all"].get("kappa_ci")
        mode, size = n.split("_", 1)
        out.append(f"| Claude {size.capitalize()} 5.5, {pretty.get(mode, mode)} | {r['A']['kappa']:.3f} | {r['B']['kappa']:.3f} | "
                   f"{ci(kall) if kall else format(r['all']['kappa'], '.3f')} | {r['all']['accuracy']:.3f} | "
                   f"{r['all']['unsup_recall']:.3f} | {cost.get('usd_per_claim', 0):.4f} | "
                   f"{cost.get('sec_per_claim', float('nan')):.2f} |")
    return out + [""]


def robustness_table():
    d = _load("robustness_test")
    if not d:
        return []
    out = ["### Robustness 1: multiple comparisons (test, Holm-Bonferroni over all 16 primary tests)", "",
           f"{d['holm_summary']['rejected']} of {d['holm_summary']['tests']} null hypotheses rejected at family-wise α = 0.05. "
           "p = two-sided paired-bootstrap p-value (2,000 resamples, so the smallest possible p is 0.0005).", "",
           "| Comparison | Metric | p | Holm threshold | Rejected |", "|---|---|---|---|---|"]
    for k, v in d["holm"].items():
        comp, met = k.rsplit(": ", 1)
        a, b = comp.split(" vs ")
        out.append(f"| {label(a)} vs {label(b)} | {'ROUGE-SU4' if met == 'rouge_su4' else 'unsupported / answer'} | "
                   f"{v['p']:.4f} | {v['holm_threshold']:.4f} | {'yes' if v['reject_h0'] else 'no'} |")
    out += ["", "### Robustness 2: by question type (test, paired vs baseline)", "",
            "| Comparison | Type | n | ΔSU4 | ΔUnsupported / answer |", "|---|---|---|---|---|"]
    for k, v in d["by_type"].items():
        a, b = k.split(" vs ")
        for t, x in v.items():
            out.append(f"| {label(a)} vs {label(b)} | {t} | {x['n']} | {diff(x['rouge_su4'])} | {diff(x['n_unsup'], 3)} |")
    return out + [""]


def confirm_table():
    out = ["### Pre-registered confirmation of M2k (fresh data, prediction committed before the runs)", "",
           "P1: unsupported claims per answer fall (CI below 0). P2: no significant ROUGE-SU4 drop (CI upper bound ≥ 0), "
           "for both scorers. Baseline: llama3.1:8b B1.", "",
           "| Data | System | n | Support rate | Fallback % | ΔUnsupported / answer | ΔSU4 (ours) | ΔSU4 (1.5.5-style) | P1 | P2 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    found = False
    for name, data in [("confirm_jtrain", "BioASQ jtrain (600)"), ("confirm_pqa", "PubMedQA (500)")]:
        d = _load(name)
        if not d:
            continue
        found = True
        for run, s in d["systems"].items():
            p = s.get("paired_vs_baseline")
            if not p:
                out.append(f"| {data} | {label(run)} | {s['n']} | {ci(s['support_rate'])} | – | – | – | – | | |")
                continue
            p1 = p["n_unsup"]["hi"] < 0
            p2 = p["rouge_su4"]["hi"] >= 0 and p["r155_su4_f"]["hi"] >= 0
            mark = "_m2k_" in run
            out.append(f"| {data} | {label(run)} | {s['n']} | {ci(s['support_rate'])} | {100 * s['fallback_rate']['mean']:.1f} | "
                       f"{diff(p['n_unsup'], 3)} | {diff(p['rouge_su4'])} | {diff(p['r155_su4_f'])} | "
                       f"{('**holds**' if p1 else '**fails**') if mark else ''} | {('**holds**' if p2 else '**fails**') if mark else ''} |")
    return out + [""] if found else []


def open_judge_table():
    ev, op = _load("main_test"), _load("main_test_open")
    if not (ev and op):
        return []
    out = ["### Robustness 3: the same test systems scored by the open judge", "",
           "Open judge = DeBERTa-v3-large distilled from the EVAL judge (see judge table); the FILTER judge used inside M1/M2 "
           "is a different model (Sonnet).", "",
           "| System | Support rate (EVAL judge) | Support rate (open judge) | ΔUnsupported / answer (EVAL) | "
           "ΔUnsupported / answer (open) |", "|---|---|---|---|---|"]
    for run, s in ev["systems"].items():
        o = op["systems"].get(run)
        if not o:
            continue
        out.append(f"| {label(run)} | {ci(s['support_rate'])} | {ci(o['support_rate'])} | "
                   f"{diff(s.get('paired_vs_baseline', {}).get('n_unsup'), 3)} | "
                   f"{diff(o.get('paired_vs_baseline', {}).get('n_unsup'), 3)} |")
    return out + [""]


def main():
    lines = ["# Results tables (generated by `python -m src.report_table`; do not edit by hand)", ""]
    lines += main_table("main_test", "Main results: BioASQ test (619 questions new in 15b)")
    lines += main_table("main_test_vs_ens", "M1/M2 on the ensemble, paired against the ensemble")
    lines += fallback_table("test")
    lines += b3_table()
    lines += main_table("main_pqa", "PubMedQA (pqa_labeled, 500 questions), llama3.1:8b")
    lines += m3_table()
    lines += judge_table()
    lines += robustness_table()
    lines += confirm_table()
    lines += open_judge_table()
    lines += main_table("main_dev", "Dev (200 questions; used for choices, shown for transparency)")
    (ROOT / "results" / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
