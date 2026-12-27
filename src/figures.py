"""Figures from results/*.json -> figures/*.png and .pdf (static; colour-blind-checked palette slots 1-3,
identity also given by marker shape and direct labels). Skips a figure if its results file is missing."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data_load import ROOT  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
OUT = ROOT / "figures"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def _load(name):
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


LABELS = {"b1_qwen2_v3": "qwen2.5 B1", "b1_qwen_v3": "qwen2.5 B1", "b1_llama3_v3": "llama3.1 B1",
          "b1_llama_v3": "llama3.1 B1", "b1_mistral_v3": "mistral B1", "b2_ensemble_v3": "ensemble B2"}
METHODS = {"m1": "M1 drop", "m1k": "M1k drop, keep if empty", "m2": "M2 rewrite", "m2k": "M2k rewrite, keep if empty"}


def label(run: str) -> str:
    r = run.split("_", 1)[1]
    if r in LABELS:
        return LABELS[r]
    m, _, base = r.partition("_")
    if m in METHODS:
        return f"{'llama' if base == 'llama3' else base} {METHODS[m]}"
    return r


def method_of(run: str) -> str:
    m = run.split("_")[1]
    return m if m in METHODS else "base"


def fig_support_vs_rouge(split="test"):
    """Two panels (llama3.1 B1 family, ensemble B2 family): support rate vs ROUGE-SU4 for each method.
    Colour = method family (drop / rewrite), filled vs hollow marker = fallback vs keep-if-empty."""
    d = _load(f"main_{split}")
    if not d:
        return
    style = {"base": (BLUE, "o", True), "m1": (ORANGE, "s", True), "m1k": (ORANGE, "s", False),
             "m2": (AQUA, "^", True), "m2k": (AQUA, "^", False)}
    short = {"base": "baseline", "m1": "M1", "m1k": "M1k", "m2": "M2", "m2k": "M2k"}
    fams = [("llama3.1:8b", lambda r: "llama" in r and "_b1_" in r or r.endswith("_llama3")),
            ("3-model ensemble", lambda r: "ensemble" in r)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, (title, sel) in zip(axes, fams):
        for run, s in d["systems"].items():
            if not sel(run):
                continue
            m = method_of(run)
            c, mk, filled = style[m]
            x, y = s["support_rate"], s["rouge_su4"]
            ax.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["lo"]], [x["hi"] - x["mean"]]],
                        yerr=[[y["mean"] - y["lo"]], [y["hi"] - y["mean"]]], fmt=mk, color=c, ms=8,
                        elinewidth=1, capsize=0, mec=c if not filled else "white", mew=1.5,
                        mfc=c if filled else "white", label=f"{short[m]}: {METHODS.get(m, 'no check').split(' ', 1)[-1] if m != 'base' else 'no check'}")
            off, ha = ((-7, -12), "right") if m == "base" else ((6, 4), "left")
            ax.annotate(short[m], (x["mean"], y["mean"]), xytext=off, textcoords="offset points",
                        fontsize=8, color=INK, ha=ha)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Claim support rate (EVAL judge), 95% CI")
    axes[0].set_ylabel("ROUGE-SU4 (ours), 95% CI")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    n = next(iter(d["systems"].values()))["n"]
    fig.suptitle(f"Support vs ROUGE, BioASQ {split} (n={n} questions)", fontsize=9, color=INK, x=0.01, ha="left")
    _save(fig, f"fig1_support_vs_rouge_{split}")


def fig_b3():
    d = _load("b3_test")
    if not d:
        return
    ks, sup, su4 = [], [], []
    for run, s in d["systems"].items():
        k = run.rsplit("_k", 1)[1] if "_k" in run else None
        if k is None:
            continue
        ks.append(int(k)), sup.append(s["support_rate"]), su4.append(s["rouge_su4"])
    order = sorted(range(len(ks)), key=lambda i: ks[i])
    ks = [ks[i] for i in order]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, vals, name in [(axes[0], [sup[i] for i in order], "Claim support rate"),
                           (axes[1], [su4[i] for i in order], "ROUGE-SU4 (ours)")]:
        m = [v["mean"] for v in vals]
        ax.fill_between(ks, [v["lo"] for v in vals], [v["hi"] for v in vals], color=BLUE, alpha=0.15, lw=0)
        ax.plot(ks, m, color=BLUE, marker="o", ms=6, mec="white", mew=1)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("snippets in prompt (top-k by BM25)")
        ax.set_title(name, fontsize=9, color=INK, loc="left")
    fig.suptitle(f"B3: context length, llama3.1:8b, test subset n={vals[0]['n']} (band = 95% CI)",
                 fontsize=9, color=INK, x=0.01, ha="left", y=1.04)
    _save(fig, "fig2_context_length")


def fig_m3():
    d = _load("m3_test")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for t, c, mk in [("factoid", ORANGE, "s"), ("yesno", BLUE, "o")]:
        cur = [p for p in d["by_type"][t]["curve"] if p["selective_accuracy_ci"]]
        x = [p["coverage"] for p in cur]
        y = [p["selective_accuracy_ci"]["mean"] for p in cur]
        ax.errorbar(x, y, yerr=[[p["selective_accuracy_ci"]["mean"] - p["selective_accuracy_ci"]["lo"] for p in cur],
                                [p["selective_accuracy_ci"]["hi"] - p["selective_accuracy_ci"]["mean"] for p in cur]],
                    color=c, marker=mk, ms=6, mec="white", mew=1, elinewidth=1, capsize=0)
        for p, xi, yi in zip(cur, x, y) if t == "factoid" else []:
            ax.annotate(f"≥{p['min_agreement']}/4", (xi, yi), xytext=(4, -10), textcoords="offset points",
                        fontsize=7, color=INK2)
        name = f"{t} (n={d['by_type'][t]['n']})" + ("" if t == "factoid" else ": samples nearly always agree")
        ax.annotate(name, (x[-1], y[-1]), xytext=(0, 12), textcoords="offset points", fontsize=8, color=INK,
                    ha="left" if t == "factoid" else "right")
    ax.set_xlabel("coverage (share of questions answered)")
    ax.set_ylabel("selective accuracy, 95% CI")
    ax.set_title("M3: answer only when samples agree (llama3.1:8b, 4 samples)", fontsize=9, color=INK, loc="left")
    _save(fig, "fig3_abstention")


def _forest(ax, rows, title, xlabel):
    """rows: (label, ci_dict, colour). Dots with 95% CI bars; zero line; filled if significant."""
    ys = list(range(len(rows)))[::-1]
    for y, (lab, d, c) in zip(ys, rows):
        sig = d["lo"] > 0 or d["hi"] < 0
        ax.plot([d["lo"], d["hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(d["mean"], y, "o", ms=7, color=c, mfc=c if sig else "white", mec=c, mew=1.5)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(4))


NAME = {"m1": "M1", "m1k": "M1k", "m2": "M2", "m2k": "M2k"}


def fig_effects():
    """Paired effect of each method vs its baseline on test: unsupported claims and ROUGE-SU4."""
    a, b = _load("main_test"), _load("main_test_vs_ens")
    if not (a and b):
        return
    col = {"m1": ORANGE, "m1k": ORANGE, "m2": AQUA, "m2k": AQUA}
    rows = []
    for d, fam in [(a, "llama3"), (b, "ensemble")]:
        for m in ["m1", "m1k", "m2", "m2k"]:
            run = f"test_{m}_{fam}"
            if run in d["systems"]:
                rows.append((f"{'llama' if fam == 'llama3' else 'ensemble'} {NAME[m]}",
                             d["systems"][run]["paired_vs_baseline"], col[m]))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    _forest(axes[0], [(l, p["n_unsup"], c) for l, p, c in rows], "Unsupported claims per answer", "paired difference vs baseline")
    _forest(axes[1], [(l, p["rouge_su4"], c) for l, p, c in rows], "ROUGE-SU4 (ours)", "paired difference vs baseline")
    fig.suptitle("Effect of each method on test (619 questions); filled = 95% CI excludes 0; "
                 "orange = drop, green = rewrite", fontsize=9, color=INK, x=0.01, ha="left")
    _save(fig, "fig4_paired_effects")


def fig_confirm():
    """M2k: post-hoc test result and the two pre-registered confirmations."""
    sets = [("main_test", "test_m2k_llama3", "BioASQ test (post hoc)"),
            ("confirm_jtrain", "jtrain_m2k_llama3", "BioASQ jtrain (pre-registered)"),
            ("confirm_pqa", "pqa_m2k_llama3", "PubMedQA (pre-registered)")]
    rows = []
    for name, run, lab in sets:
        d = _load(name)
        if d and run in d["systems"]:
            rows.append((lab, d["systems"][run]["paired_vs_baseline"]))
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.4), sharey=True)
    _forest(axes[0], [(l, p["n_unsup"], AQUA) for l, p in rows], "P1: unsupported claims / answer", "M2k − baseline")
    _forest(axes[1], [(l, p["rouge_su4"], AQUA) for l, p in rows], "P2: ROUGE-SU4 (ours)", "M2k − baseline")
    _forest(axes[2], [(l, p["r155_su4_f"], AQUA) for l, p in rows], "P2: ROUGE-SU4 (1.5.5-style)", "M2k − baseline")
    fig.suptitle("M2k (llama3.1:8b): P1 predicts a CI below 0, P2 predicts a CI that reaches 0",
                 fontsize=9, color=INK, x=0.01, ha="left", y=1.06)
    _save(fig, "fig5_preregistered")


def fig_judges():
    """Agreement (Cohen's kappa, 95% bootstrap CI over the 200 labelled claims) of every judge with the humans."""
    bt = _load("judge_backtest")
    if not bt:
        return
    pretty = {"claim_opus": "Claude Opus, per claim", "claim_sonnet": "Claude Sonnet, per claim (FILTER)",
              "claim_haiku": "Claude Haiku, per claim (EVAL)", "batch_sonnet": "Claude Sonnet, per answer",
              "batch_opus": "Claude Opus, per answer", "batch_haiku": "Claude Haiku, per answer",
              "open_deberta_distilled": "DeBERTa distilled from Haiku (open)",
              "minicheck_t5": "MiniCheck-Flan-T5-Large (open)"}
    rows = []
    for k, lab in pretty.items():
        r = bt.get(k)
        if not r:
            continue
        ci_ = r["all"].get("kappa_ci") or r.get("kappa_ci")
        if isinstance(ci_, list):
            ci_ = {"mean": r["all"]["kappa"], "lo": ci_[0], "hi": ci_[1]}
        if ci_:
            rows.append((lab, ci_, BLUE if k.startswith(("claim", "batch")) else ORANGE))
    rows.sort(key=lambda r: r[1]["mean"])
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    _forest(ax, rows, "Judge agreement with 200 hand-labelled claims", "Cohen's κ (95% CI); blue = Claude, orange = open")
    ax.axvline(0, color=INK2, lw=1, ls="--")
    _save(fig, "fig6_judges")


def fig_by_type():
    d = _load("robustness_test")
    if not d:
        return
    types = ["yesno", "factoid", "list", "summary"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    rows_u, rows_r = [], []
    for m, c in [("m1", ORANGE), ("m2k", AQUA)]:
        k = f"test_{m}_llama3 vs test_b1_llama3_v3"
        for t in types:
            x = d["by_type"][k][t]
            rows_u.append((f"{NAME[m]} {t} (n={x['n']})", x["n_unsup"], c))
            rows_r.append((f"{NAME[m]} {t} (n={x['n']})", x["rouge_su4"], c))
    _forest(axes[0], rows_u, "Unsupported claims per answer", "paired difference vs llama B1")
    _forest(axes[1], rows_r, "ROUGE-SU4 (ours)", "paired difference vs llama B1")
    fig.suptitle("By question type (test, llama3.1:8b): M1 drop (orange) vs M2k rewrite-and-keep (green)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    _save(fig, "fig7_by_type")


def fig_pipeline():
    """Method overview (static diagram, no data)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    ax.set_xlim(0, 104), ax.set_ylim(0, 32), ax.axis("off")

    def box(x, y, w, h, text, c=INK2, fill="white", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=c, lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))

    box(1, 13, 13, 7, "question +\ngold snippets")
    box(19, 13, 14, 7, "generator\n(qwen / llama /\nmistral, ensemble)")
    box(38, 13, 12, 7, "split answer\ninto claims")
    box(55, 13, 13, 7, "FILTER judge\n(Claude Sonnet)\nper claim", c=BLUE)
    box(74, 24, 12, 6, "M1: drop", c=ORANGE)
    box(74, 15.5, 12, 6, "M2: rewrite\nfrom evidence", c=AQUA)
    box(74, 6, 12, 7, "nothing left?\nM1/M2: fallback\nM1k/M2k: keep", c=INK2)
    box(90, 13, 13, 7, "EVAL judge\n(Claude Haiku)\n+ ROUGE", c=BLUE)
    for a in [(14.6, 16.5, 18.4, 16.5), (33.6, 16.5, 37.4, 16.5), (50.6, 16.5, 54.4, 16.5)]:
        arrow(*a)
    for y in (27, 18.5, 9.5):
        arrow(68.6, 16.5, 73.4, y)
        arrow(86.6, y, 89.4, 16.5)
    ax.text(1, 2, "Two different judges: the one that filters (Sonnet) never scores its own output. "
            "Both were chosen on 200 hand-labelled dev claims.", fontsize=7.5, color=INK2)
    _save(fig, "fig0_pipeline")


if __name__ == "__main__":
    fig_pipeline()
    fig_support_vs_rouge("test")
    fig_support_vs_rouge("dev")
    fig_b3()
    fig_m3()
    fig_effects()
    fig_confirm()
    fig_judges()
    fig_by_type()
