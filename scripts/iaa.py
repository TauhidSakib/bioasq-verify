"""Inter-annotator agreement: round-1 labels (annotation/labels.csv) vs an independent round 2
(annotation/labels_round2.csv), and each judge's agreement with each round and with the claims both rounds agree on.

No model calls: judge verdicts come from the back-test caches. Writes results/iaa.json.
Usage: python scripts/iaa.py
"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src.data_load import ROOT  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402

JUDGES = {"claude_haiku_eval": "judge_bt_claim_haiku", "claude_sonnet_filter": "judge_bt_claim_sonnet",
          "claude_opus": "judge_claude_dev"}


def kappa_ci(a, b, n_boot=2000, seed=13):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    ks = [agreement(list(a[i]), list(b[i]))["kappa"] for i in rng.integers(0, len(a), size=(n_boot, len(a)))]
    return {"kappa": agreement(list(a), list(b))["kappa"], "lo": float(np.nanpercentile(ks, 2.5)),
            "hi": float(np.nanpercentile(ks, 97.5))}


def main():
    r1 = load_labels()
    p2 = ROOT / "annotation" / "labels_round2.csv"
    if not p2.exists():
        sys.exit("annotation/labels_round2.csv missing: run annotation/sheet.py import2 first")
    r2 = {r["claim_id"]: r["label"] for r in csv.DictReader(open(p2)) if r["label"]}
    both = sorted(c for c in r1 if c in r2 and r1[c] != "unclear" and r2[c] != "unclear")
    s1 = [r1[c] == "supported" for c in both]
    s2 = [r2[c] == "supported" for c in both]
    agree = [c for c in both if (r1[c] == "supported") == (r2[c] == "supported")]
    out = {"n_round2": len(r2), "n_both_clear": len(both),
           "round2_counts": {k: sum(v == k for v in r2.values()) for k in ["supported", "not_supported", "unclear"]},
           "raw_agreement": len(agree) / len(both),
           "humans": kappa_ci(s1, s2),
           "confusion": {f"r1_{a}_r2_{b}": sum((r1[c] == a) and (r2[c] == b) for c in both)
                         for a in ["supported", "not_supported"] for b in ["supported", "not_supported"]},
           "judges": {}}
    for name, cache in JUDGES.items():
        v = {}
        for line in open(ROOT / "outputs" / f"{cache}.jsonl"):
            r = json.loads(line)
            v[r.get("claim_id", r.get("key"))] = r["verdict"] == "supported"
        res = {}
        for part, ids, gold in [("vs_round1", both, r1), ("vs_round2", both, r2), ("vs_agreed", agree, r1)]:
            ids = [c for c in ids if c in v]
            res[part] = kappa_ci([v[c] for c in ids], [gold[c] == "supported" for c in ids])
            res[part]["n"] = len(ids)
        out["judges"][name] = res
    (ROOT / "results" / "iaa.json").write_text(json.dumps(out, indent=2))
    h = out["humans"]
    print(f"humans: kappa {h['kappa']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}], raw agreement {out['raw_agreement']:.3f}, "
          f"n={len(both)}")
    for n, r in out["judges"].items():
        print(n, {k: round(x["kappa"], 3) for k, x in r.items()})


if __name__ == "__main__":
    main()
