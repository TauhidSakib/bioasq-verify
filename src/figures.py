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


def label(run: str) -> str:
    r = run.split("_", 1)[1]
    for a, b in [("b1_qwen2_v3", "qwen2.5 B1"), ("b1_qwen_v3", "qwen2.5 B1"), ("b1_llama3_v3", "llama3.1 B1"),
                 ("b1_llama_v3", "llama3.1 B1"), ("b1_mistral_v3", "mistral B1"), ("b2_ensemble_v3", "ensemble B2"),
                 ("m1_llama3", "llama M1 drop"), ("m2_llama3", "llama M2 rewrite"),
                 ("m1_ensemble", "ensemble M1 drop"), ("m2_ensemble", "ensemble M2 rewrite")]:
        if r == a:
            return b
    return r


def fig_support_vs_rouge(split="test"):
    d = _load(f"main_{split}")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    style = {"b": (BLUE, "o", "baseline"), "m1": (ORANGE, "s", "M1 drop"), "m2": (AQUA, "^", "M2 rewrite")}
    seen = set()
    for run, s in d["systems"].items():
        kind = "m1" if "_m1_" in run else "m2" if "_m2_" in run else "b"
        c, mk, lab = style[kind]
        x, y = s["support_rate"], s["rouge_su4"]
        ax.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["lo"]], [x["hi"] - x["mean"]]],
                    yerr=[[y["mean"] - y["lo"]], [y["hi"] - y["mean"]]], fmt=mk, color=c, ms=7, elinewidth=1,
                    capsize=0, mec="white", mew=1, label=None if lab in seen else lab)
        seen.add(lab)
        ax.annotate(label(run), (x["mean"], y["mean"]), xytext=(5, 4), textcoords="offset points",
                    fontsize=7, color=INK)
    ax.set_xlabel("Claim support rate (EVAL judge), 95% CI")
    ax.set_ylabel("ROUGE-SU4 (ours), 95% CI")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(f"Support vs ROUGE, BioASQ {split} (n={next(iter(d['systems'].values()))['n']})",
                 fontsize=9, color=INK, loc="left")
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


if __name__ == "__main__":
    fig_support_vs_rouge("test")
    fig_support_vs_rouge("dev")
    fig_b3()
    fig_m3()
