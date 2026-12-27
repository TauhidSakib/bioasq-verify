"""Build the paper draft: paper/paper.src.tex -> paper/paper.tex -> paper/bioasq-verify-draft.pdf.

Every number comes from results/*.json through the same tokens as the README ({{name:path:fmt}}, see
scripts/build_docs.py); {{LTX:fn}} inserts a LaTeX table built below. A missing value is an error.
Needs pdflatex (e.g. TinyTeX). Usage: python scripts/build_paper.py
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_docs import render  # noqa: E402

from src.data_load import ROOT  # noqa: E402

PAPER = ROOT / "paper"
TOKEN = re.compile(r"\{\{(.+?)\}\}")


def R(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def m(s: str) -> str:
    return s.replace("-", r"\textminus{}")


def ci(d, nd=3):
    return m(f"{d['mean']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]")


def df(d, nd=4):
    s = m(f"{d['mean']:+.{nd}f} [{d['lo']:+.{nd}f}, {d['hi']:+.{nd}f}]")
    return s if d["significant"] else s + r"$^{\circ}$"


NAMES = {"b1_llama3_v3": "llama3.1:8b B1", "b1_qwen2_v3": "qwen2.5:7b B1", "b1_mistral_v3": "mistral:7b B1",
         "b2_ensemble_v3": "Ensemble B2", "m1_llama3": "llama M1 (drop)", "m1k_llama3": "llama M1k",
         "m2_llama3": "llama M2 (rewrite)", "m2k_llama3": "llama M2k", "m1_ensemble": "Ens. M1 (drop)",
         "m1k_ensemble": "Ens. M1k", "m2_ensemble": "Ens. M2 (rewrite)", "m2k_ensemble": "Ens. M2k"}


def name(run):
    return NAMES.get(run.split("_", 1)[1], run)


def tab_main():
    a, b = R("main_test"), R("main_test_vs_ens")
    rows = []
    for run in ["test_b1_qwen2_v3", "test_b1_mistral_v3", "test_b1_llama3_v3", "test_m1_llama3", "test_m1k_llama3",
                "test_m2_llama3", "test_m2k_llama3"]:
        rows.append((run, a["systems"][run]))
    rows.append(None)
    for run in ["test_b2_ensemble_v3", "test_m1_ensemble", "test_m1k_ensemble", "test_m2_ensemble", "test_m2k_ensemble"]:
        rows.append((run, b["systems"][run]))
    out = [r"\begin{table}[htbp]\centering\small", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{lcccccc}", r"\toprule",
           r"System & Support rate & Unsup./answer & Fallback & ROUGE-SU4 & $\Delta$SU4 & $\Delta$Unsup./answer \\",
           r"\midrule"]
    for r in rows:
        if r is None:
            out.append(r"\midrule")
            continue
        run, s = r
        p = s.get("paired_vs_baseline", {})
        out.append(f"{name(run)} & {ci(s['support_rate'])} & {s['unsup_per_q']['mean']:.2f} & "
                   f"{100 * s['fallback_rate']['mean']:.1f}\\% & {s['rouge_su4']['mean']:.4f} & "
                   f"{df(p['rouge_su4']) if 'rouge_su4' in p else '--'} & {df(p['n_unsup'], 3) if 'n_unsup' in p else '--'} \\\\")
    out += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
            r"\caption{BioASQ test (619 questions new in 15b). Support rate: share of claims the EVAL judge accepts "
            r"(pooled, 95\% bootstrap CI). $\Delta$: paired difference with 95\% CI against llama3.1:8b B1 (upper block; "
            r"qwen and mistral rows are compared with llama too) or the ensemble B2 (lower block). "
            r"$^{\circ}$ = CI includes 0 (not significant).}", r"\label{tab:main}", r"\end{table}"]
    return "\n".join(out)


def tab_judges():
    bt = R("judge_backtest")
    pretty = [("claim_opus", "Claude Opus 5.5, per claim"), ("claim_sonnet", "Claude Sonnet 5.5, per claim (FILTER)"),
              ("claim_haiku", "Claude Haiku 5.5, per claim (EVAL)"), ("batch_sonnet", "Claude Sonnet 5.5, per answer"),
              ("batch_opus", "Claude Opus 5.5, per answer"), ("batch_haiku", "Claude Haiku 5.5, per answer"),
              ("open_deberta_distilled", "DeBERTa-v3-large distilled from Haiku"),
              ("minicheck_t5", "MiniCheck-Flan-T5-Large")]
    out = [r"\begin{table}[htbp]\centering\small", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{lccc}", r"\toprule",
           r"Judge & $\kappa$ half B & $\kappa$ all [95\% CI] & \$/claim \\", r"\midrule"]
    for k, lab in pretty:
        r = bt.get(k)
        if not r:
            continue
        c = r["all"].get("kappa_ci") or r.get("kappa_ci")
        call = (ci(c) if isinstance(c, dict) else f"{r['all']['kappa']:.3f} [{c[0]:.3f}, {c[1]:.3f}]") if c else f"{r['all']['kappa']:.3f}"
        out.append(f"{lab} & {r['B']['kappa']:.3f} & {call} & {r.get('cost', {}).get('usd_per_claim', 0):.4f} \\\\")
    ag = R("judge_agreement")
    out.append(f"Quote + DeBERTa NLI (first design) & {ag['heldout_B']['eval']['kappa']:.3f} & "
               f"{ag['all_clear']['eval']['kappa']:.3f} & 0 \\\\")
    out += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
            r"\caption{Agreement (Cohen's $\kappa$) with 200 hand-labelled dev claims. Settings were chosen on half A "
            r"and are reported on held-out half B; \$ = list price reported by the Claude CLI.}",
            r"\label{tab:judges}", r"\end{table}"]
    return "\n".join(out)


def tab_confirm():
    out = [r"\begin{table}[htbp]\centering\small", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{llcc}", r"\toprule",
           r"Data & System & $\Delta$Unsup./answer & $\Delta$SU4 (ours / 1.5.5-style) \\", r"\midrule"]
    for f, data in [("main_test", r"BioASQ test$^{\dagger}$"), ("confirm_jtrain", "BioASQ jtrain"),
                    ("confirm_pqa", "PubMedQA")]:
        d = R(f)
        for run, s in d["systems"].items():
            if not run.endswith("_m2k_llama3"):
                continue
            p = s["paired_vs_baseline"]
            out.append(f"{data} & llama M2k & {df(p['n_unsup'], 3)} & {df(p['rouge_su4'])} / {df(p['r155_su4_f'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
            r"\caption{M2k against llama3.1:8b B1. $^{\dagger}$Post hoc (M2k was defined after seeing these results). "
            r"jtrain and PubMedQA were run after the prediction was committed. $^{\circ}$ = CI includes 0.}",
            r"\label{tab:confirm}", r"\end{table}"]
    return "\n".join(out)


def tab_b3():
    d = R("b3_test")
    out = [r"\begin{table}[htbp]\centering\small", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{lccc}", r"\toprule",
           r"Snippets & Support rate & ROUGE-SU4 & Words \\", r"\midrule"]
    for run, s in d["systems"].items():
        if "_k" not in run:
            continue
        out.append(f"{run.rsplit('_k', 1)[1]} & {ci(s['support_rate'])} & {ci(s['rouge_su4'], 4)} & {s['words']['mean']:.1f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
            r"\caption{B3: top-$k$ snippets by BM25, llama3.1:8b, 200 test questions. No paired ROUGE-SU4 difference "
            r"against $k=5$ is significant.}", r"\label{tab:b3}", r"\end{table}"]
    return "\n".join(out)


def esc(s: str) -> str:
    s = re.sub(r"(?<![A-Za-z])-(?=\d)", r"\\textminus{}", s)
    return s.replace("%", r"\%").replace("(not significant)", r"(n.s.)").replace("_", r"\_")


def main():
    src = (PAPER / "paper.src.tex").read_text()
    fns = {"main": tab_main, "judges": tab_judges, "confirm": tab_confirm, "b3": tab_b3}

    def sub(m):
        t = m.group(1)
        if t.startswith("LTX:"):
            return fns[t[4:]]()
        return esc(render(t))
    out = TOKEN.sub(sub, src)
    (PAPER / "paper.tex").write_text("% Generated by scripts/build_paper.py from paper.src.tex. Edit the source.\n" + out)
    figs = PAPER / "figures"
    figs.mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.pdf"):
        shutil.copy(f, figs / f.name)
    for _ in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=PAPER,
                           capture_output=True, text=True)
        if p.returncode:
            print(p.stdout[-3000:])
            sys.exit("pdflatex failed")
    shutil.move(PAPER / "paper.pdf", PAPER / "bioasq-verify-draft.pdf")
    for ext in ("aux", "log", "out"):
        (PAPER / f"paper.{ext}").unlink(missing_ok=True)
    print(f"wrote {PAPER / 'bioasq-verify-draft.pdf'} ({len(TOKEN.findall(src))} values/tables filled)")


if __name__ == "__main__":
    main()
