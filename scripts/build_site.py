"""Build site/data.json for the results explorer from results/ (no BioASQ text: only per-question numbers).

Every number the explorer shows is computed here with the same functions and seeds as the paper
(src.stats.paired_boot, src.main_eval.ratio_ci), so the "All types" rows equal results/*.json.
    python scripts/build_site.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.main_eval import ratio_ci  # noqa: E402
from src.stats import boot_ci, paired_boot  # noqa: E402

RES = ROOT / "results"
TYPES = ["yesno", "factoid", "list", "summary"]
METRICS = ["rouge_su4", "r155_su4_f", "n_unsup", "fully_sup", "words"]

# dataset -> (label, perq files, {system: baseline})
DATASETS = {
    "test": ("BioASQ test", ["main_test_perq.jsonl", "main_test_vs_ens_perq.jsonl"], {
        "test_m1_llama3": "test_b1_llama3_v3", "test_m1k_llama3": "test_b1_llama3_v3",
        "test_m2_llama3": "test_b1_llama3_v3", "test_m2k_llama3": "test_b1_llama3_v3",
        "test_b1_qwen2_v3": "test_b1_llama3_v3", "test_b1_mistral_v3": "test_b1_llama3_v3",
        "test_b2_ensemble_v3": "test_b1_llama3_v3",
        "test_m1_ensemble": "test_b2_ensemble_v3", "test_m1k_ensemble": "test_b2_ensemble_v3",
        "test_m2_ensemble": "test_b2_ensemble_v3", "test_m2k_ensemble": "test_b2_ensemble_v3"}),
    "jtrain": ("Pre-registered: older BioASQ", ["confirm_jtrain_perq.jsonl"], {
        "jtrain_m1_llama3": "jtrain_b1_llama3_v3", "jtrain_m2_llama3": "jtrain_b1_llama3_v3",
        "jtrain_m2k_llama3": "jtrain_b1_llama3_v3"}),
    "pubmedqa": ("Pre-registered: PubMedQA", ["confirm_pqa_perq.jsonl"], {
        "pqa_m1_llama3": "pqa_b1_llama3_v3", "pqa_m2_llama3": "pqa_b1_llama3_v3",
        "pqa_m2k_llama3": "pqa_b1_llama3_v3"}),
    "dev": ("BioASQ dev", ["main_dev_perq.jsonl"], {
        "dev_m1_llama3": "dev_b1_llama_v3", "dev_m1k_llama3": "dev_b1_llama_v3",
        "dev_m2_llama3": "dev_b1_llama_v3", "dev_m2k_llama3": "dev_b1_llama_v3",
        "dev_b2_ensemble_v3": "dev_b1_llama_v3",
        "dev_m1_ensemble": "dev_b2_ensemble_v3", "dev_m1k_ensemble": "dev_b2_ensemble_v3",
        "dev_m2_ensemble": "dev_b2_ensemble_v3", "dev_m2k_ensemble": "dev_b2_ensemble_v3"}),
    "b3": ("Context length (B3)", ["b3_test_perq.jsonl"], {
        "test_b3_llama3_k1": "test_b3_llama3_k5", "test_b3_llama3_k3": "test_b3_llama3_k5",
        "test_b3_llama3_k10": "test_b3_llama3_k5", "test_b1_llama3_v3": "test_b3_llama3_k5"}),
}


def name(run: str) -> dict:
    """Readable method and generator for a run id."""
    gen = "Ensemble" if "ensemble" in run else "Llama 3.1 8B" if "llama" in run else \
        "Qwen 2.5 7B" if "qwen" in run else "Mistral 7B" if "mistral" in run else run
    parts = run.split("_")
    m = parts[1]
    method = {"b1": "B1 baseline", "b2": "B2 ensemble", "m1": "M1 drop", "m1k": "M1k drop, keep if empty",
              "m2": "M2 rewrite", "m2k": "M2k rewrite, keep if empty"}.get(m)
    if m == "b3":
        method = f"B3 top-{parts[-1][1:]} snippets"
    if run == "test_b1_llama3_v3" and "b3" not in m:
        method = "B1 baseline"
    return {"method": method or m, "generator": gen, "code": m.upper()}


def r(x: float, nd: int = 5) -> float:
    return round(float(x), nd)


def ci(d: dict, nd: int = 5) -> dict:
    out = {"mean": r(d["mean"], nd), "lo": r(d["lo"], nd), "hi": r(d["hi"], nd), "n": d["n"]}
    if "significant" in d:
        out["sig"] = d["significant"]
    return out


def load_perq(files: list[str]) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = defaultdict(dict)
    for fn in files:
        for line in open(RES / fn):
            row = json.loads(line)
            runs[row["run"]][row["qid"]] = row
    return runs


def summarise(rows: list[dict]) -> dict:
    return {"support_rate": ci(ratio_ci([x["n_sup"] for x in rows], [x["n_claims"] for x in rows])),
            "unsup_per_q": ci(boot_ci([x["n_unsup"] for x in rows])),
            "fully_sup": ci(boot_ci([x["fully_sup"] for x in rows])),
            "fallback_rate": ci(boot_ci([x["fallback"] for x in rows])),
            "rouge_su4": ci(boot_ci([x["rouge_su4"] for x in rows])),
            "r155_su4_f": ci(boot_ci([x["r155_su4_f"] for x in rows])),
            "words": ci(boot_ci([x["words"] for x in rows]), 2), "n": len(rows)}


def build_dataset(label: str, files: list[str], pairs: dict[str, str]) -> dict:
    runs = load_perq(files)
    systems = {}
    for run, qrows in runs.items():
        entry = {**name(run), "baseline": pairs.get(run), "by_type": {}}
        if "b3" in files[0] and run == "test_b1_llama3_v3":
            entry["method"] = "B1 all snippets"
        for t in ["all"] + TYPES:
            rows = [x for x in qrows.values() if t == "all" or x["type"] == t]
            if not rows:
                continue
            cell = summarise(rows)
            base = pairs.get(run)
            if base:
                b = runs[base]
                common = [x for x in rows if x["qid"] in b]
                cell["paired"] = {m: ci(paired_boot([x[m] for x in common], [b[x["qid"]][m] for x in common]),
                                        2 if m == "words" else 5) for m in METRICS}
            entry["by_type"][t] = cell
        systems[run] = entry
    return {"label": label, "systems": systems}


def main():
    jb = json.loads((RES / "judge_backtest.json").read_text())
    judges = {}
    for k, v in jb.items():
        judges[k] = {part: {m: (r(v[part][m], 4) if isinstance(v[part].get(m), float) else v[part].get(m))
                            for m in ("n", "accuracy", "kappa", "unsup_precision", "unsup_recall", "unsup_f1")}
                     for part in ("A", "B", "all") if part in v}
        if "kappa_ci" in v.get("all", {}):
            judges[k]["all"]["kappa_ci"] = [r(x, 4) for x in (v["all"]["kappa_ci"]["lo"], v["all"]["kappa_ci"]["hi"])] \
                if isinstance(v["all"]["kappa_ci"], dict) else v["all"]["kappa_ci"]
        c = v.get("cost")
        if isinstance(c, dict):
            judges[k]["cost"] = {a: (r(b, 4) if isinstance(b, float) else b) for a, b in c.items()}
    rob = json.loads((RES / "robustness_test.json").read_text())
    costs = json.loads((RES / "costs.json").read_text())
    m3 = json.loads((RES / "m3_test.json").read_text())
    data = {
        "source": "results/ in github.com/TauhidSakib/bioasq-verify; built by scripts/build_site.py",
        "types": TYPES,
        "datasets": {k: build_dataset(*v) for k, v in DATASETS.items()},
        "judges": judges,
        "holm": rob["holm"], "holm_summary": rob["holm_summary"],
        "m3": m3,
        "costs": {"total_usd_list_price": costs["total_usd_list_price"], "refused_claims": costs["refused_claims"],
                  "judged_claims_unique": costs["judged_claims_unique"],
                  "per_cache": {k: {"role": v.get("role"), "calls": v.get("calls"), "usd": v.get("usd_list_price")}
                                for k, v in costs["per_cache"].items()}},
    }
    out = ROOT / "site" / "data.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    # self-check: "all" rows must equal the paper's results files
    mt = json.loads((RES / "main_test.json").read_text())["systems"]["test_m2k_llama3"]
    mine = data["datasets"]["test"]["systems"]["test_m2k_llama3"]["by_type"]["all"]
    assert abs(mine["paired"]["rouge_su4"]["lo"] - mt["paired_vs_baseline"]["rouge_su4"]["lo"]) < 1e-5
    assert abs(mine["support_rate"]["mean"] - mt["support_rate"]["mean"]) < 1e-5
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
