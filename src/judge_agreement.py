"""Validate the support judges against hand labels (annotation/claims_to_label.csv).

Protocol (fixed before seeing labels):
- "unclear" labels are excluded from agreement and counted separately.
- Labelled claims are split at random (seed) into halves A and B.
- The judge variant and NLI threshold are chosen on half A by Cohen's kappa
  (mean over the filter and eval judges, so both use the same rule), then
  agreement is reported on held-out half B and on all labels.
Writes results/judge_agreement.json and annotation/labels.csv (claim_id + label only).
"""
from __future__ import annotations

import csv
import json
import random

from .data_load import ROOT, load_config
from .verify import decide

VARIANTS = ["quote_only", "quote+nli_span", "quote+nli_snippet", "quote+nli_either", "nli_any"]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
JUDGES = {"filter": "judge_filter_dev", "eval": "judge_eval_dev"}


def load_labels() -> dict[str, str]:
    rows = list(csv.DictReader(open(ROOT / "annotation" / "claims_to_label.csv")))
    return {r["claim_id"]: r["label"] for r in rows if r["label"]}


def load_judge(cache: str) -> dict[str, dict]:
    out = {}
    for line in (ROOT / "outputs" / f"{cache}.jsonl").read_text().splitlines():
        r = json.loads(line)
        out[r["claim_id"]] = r
    return out


def decide_safe(rec: dict, variant: str, thr: float) -> bool:
    if variant == "nli_any" and rec.get("p_any") is None:
        return False
    return decide(rec, variant, thr)


def agreement(pred: list[bool], gold: list[bool]) -> dict:
    """True = supported. The 'positive' class for precision/recall is UNSUPPORTED."""
    n = len(gold)
    if n == 0:
        return {"n": 0}
    acc = sum(p == g for p, g in zip(pred, gold)) / n
    ps, gs = sum(pred) / n, sum(gold) / n
    pe = ps * gs + (1 - ps) * (1 - gs)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    tp = sum((not p) and (not g) for p, g in zip(pred, gold))
    fp = sum((not p) and g for p, g in zip(pred, gold))
    fn = sum(p and (not g) for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": n, "accuracy": acc, "kappa": kappa, "unsup_precision": prec, "unsup_recall": rec,
            "unsup_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "judge_support_rate": ps, "human_support_rate": gs}


def main() -> dict:
    cfg = load_config()
    labels = load_labels()
    judges = {k: load_judge(v) for k, v in JUDGES.items()}
    clear = sorted(cid for cid, lab in labels.items() if lab in ("supported", "not_supported"))
    shuffled = clear[:]
    random.Random(cfg["seed"]).shuffle(shuffled)
    half_a, half_b = shuffled[: len(shuffled) // 2], shuffled[len(shuffled) // 2:]

    def score(ids, judge, variant, thr):
        ids = [i for i in ids if i in judges[judge]]
        return agreement([decide_safe(judges[judge][i], variant, thr) for i in ids],
                         [labels[i] == "supported" for i in ids])

    grid = []
    for v in VARIANTS:
        for t in ([None] if v == "quote_only" else THRESHOLDS):
            thr = 0.5 if t is None else t
            ka = [score(half_a, j, v, thr)["kappa"] for j in JUDGES]
            grid.append({"variant": v, "thr": t, "kappa_A_filter": ka[0], "kappa_A_eval": ka[1],
                         "kappa_A_mean": sum(ka) / 2})
    best = max(grid, key=lambda g: g["kappa_A_mean"])
    thr = 0.5 if best["thr"] is None else best["thr"]
    found = {j: sum(1 for i in clear if i in judges[j] and judges[j][i]["match"]["found"]) for j in JUDGES}
    fuzzy = {j: sum(1 for i in clear if i in judges[j] and judges[j][i]["match"]["found"]
                    and not judges[j][i]["match"]["exact"]) for j in JUDGES}
    res = {
        "n_labelled": len(labels),
        "label_counts": {lab: sum(1 for x in labels.values() if x == lab)
                         for lab in ("supported", "not_supported", "unclear")},
        "n_half_A": len(half_a), "n_half_B": len(half_b),
        "chosen": {"variant": best["variant"], "thr": thr, "chosen_on": "half A, mean kappa of both judges"},
        "heldout_B": {j: score(half_b, j, best["variant"], thr) for j in JUDGES},
        "all_clear": {j: score(clear, j, best["variant"], thr) for j in JUDGES},
        "quote_found": found, "fuzzy_matches_among_found": fuzzy,
        "grid": grid,
    }
    (ROOT / "results" / "judge_agreement.json").write_text(json.dumps(res, indent=2))
    with open(ROOT / "annotation" / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "label"])
        for cid in sorted(labels):
            w.writerow([cid, labels[cid]])
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("label_counts", "chosen", "heldout_B", "all_clear", "quote_found",
                                        "fuzzy_matches_among_found")}, indent=2))
