"""Where does M1's ROUGE change come from? Split paired ROUGE-SU4 differences into questions where M1
replaced the answer with the fallback sentence and questions where it did not. Post-hoc analysis of
the frozen test runs (no setting was changed after it). Writes results/fallback_analysis_<split>.json."""
from __future__ import annotations

import json
import sys

import numpy as np

from .data_load import ROOT
from .stats import paired_boot

PAIRS = {"test": [("test_m1_llama3", "test_b1_llama3_v3"), ("test_m1_ensemble", "test_b2_ensemble_v3")],
         "dev": [("dev_m1_llama3", "dev_b1_llama_v3"), ("dev_m1_ensemble", "dev_b2_ensemble_v3")]}


def main(split="test"):
    by = {}
    for line in open(ROOT / "results" / f"main_{split}_perq.jsonl"):
        r = json.loads(line)
        by.setdefault(r["run"], {})[r["qid"]] = r
    res = {}
    for m, b in PAIRS[split]:
        if m not in by:
            continue
        keep = [q for q in by[m] if not by[m][q]["fallback"]]
        fb = [q for q in by[m] if by[m][q]["fallback"]]
        res[m] = {"baseline": b, "n": len(by[m]), "n_fallback": len(fb),
                  "non_fallback_dSU4": paired_boot([by[m][q]["rouge_su4"] for q in keep],
                                                   [by[b][q]["rouge_su4"] for q in keep]),
                  "fallback_baseline_SU4": float(np.mean([by[b][q]["rouge_su4"] for q in fb])),
                  "fallback_m1_SU4": float(np.mean([by[m][q]["rouge_su4"] for q in fb])),
                  "fallback_by_type": {t: sum(by[m][q]["type"] == t for q in fb)
                                       for t in ("yesno", "factoid", "list", "summary")},
                  "fallback_baseline_unsup": float(np.mean([by[b][q]["n_unsup"] for q in fb])),
                  "fallback_baseline_claims": float(np.mean([by[b][q]["n_claims"] for q in fb]))}
        d = res[m]["non_fallback_dSU4"]
        print(f"{m}: fallback {len(fb)}/{len(by[m])} {res[m]['fallback_by_type']}; non-fallback dSU4 {d['mean']:+.4f} "
              f"[{d['lo']:+.4f},{d['hi']:+.4f}]; fallback SU4 {res[m]['fallback_baseline_SU4']:.3f} -> "
              f"{res[m]['fallback_m1_SU4']:.3f}; baseline unsup/claims on those "
              f"{res[m]['fallback_baseline_unsup']:.2f}/{res[m]['fallback_baseline_claims']:.2f}")
    (ROOT / "results" / f"fallback_analysis_{split}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
