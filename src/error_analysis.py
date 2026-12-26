"""Error analysis: 50 claims the EVAL judge rejected (test, llama3.1:8b B1), seeded sample,
categorised by an LLM (claude-sonnet-5-5, prompts/error_cat_v1.txt). Not hand-checked; stated as such.
Writes results/error_analysis.json and annotation/error_sample.jsonl (gitignored: contains snippets)."""
from __future__ import annotations

import json
import random
from collections import Counter

from .claude_judge import call, parse_json
from .data_load import ROOT, load_config, load_split
from .pipeline import claim_items
from .score_runs import load_run

MODEL, RUN, N = "claude-sonnet-5-5", "test_b1_llama3_v3", 50
CATS = ["extra_detail", "changed_fact", "overclaim", "reversed", "background_knowledge", "actually_supported", "other"]


def main():
    cfg = load_config()
    qs = {q["id"]: q for q in load_split("test")}
    ev = {}
    for line in open(ROOT / "outputs" / f"{cfg['judges']['eval']['cache']}.jsonl"):
        r = json.loads(line)
        ev[r["claim_id"]] = r
    pool = [(rec, it) for rec in load_run(RUN) for it in claim_items(rec)
            if it["claim_id"] in ev and ev[it["claim_id"]]["verdict"] == "not_supported"]
    random.Random(cfg["seed"]).shuffle(pool)
    sample = pool[:N]
    tmpl = (ROOT / "prompts" / "error_cat_v1.txt").read_text()
    out_path = ROOT / "annotation" / "error_sample.jsonl"
    done = {json.loads(l)["claim_id"]: json.loads(l) for l in open(out_path)} if out_path.exists() else {}
    with open(out_path, "a") as f:
        for rec, it in sample:
            if it["claim_id"] in done:
                continue
            res = call(tmpl.format(snippets="\n".join(f"- {s}" for s in it["snippets"]),
                                   question=qs[rec["qid"]]["question"], claim=it["claim"]), model=MODEL)
            j = parse_json(res["text"])
            row = {"claim_id": it["claim_id"], "type": rec["type"], "claim": it["claim"],
                   "category": j.get("category", "other") if j.get("category") in CATS else "other",
                   "reason": j.get("reason", ""), "cost_usd": res["cost_usd"]}
            f.write(json.dumps(row) + "\n")
            done[it["claim_id"]] = row
    rows = [done[it["claim_id"]] for _, it in sample]
    c = Counter(r["category"] for r in rows)
    res = {"run": RUN, "n_pool": len(pool), "n": len(rows), "categoriser": MODEL,
           "counts": {k: c.get(k, 0) for k in CATS},
           "by_type": {t: dict(Counter(r["category"] for r in rows if r["type"] == t)) for t in sorted({r["type"] for r in rows})},
           "examples": {k: [r["claim"] for r in rows if r["category"] == k][:2] for k in CATS},
           "cost_usd": sum(r["cost_usd"] or 0 for r in rows)}
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("n_pool", "n", "counts", "cost_usd")}, indent=1))


if __name__ == "__main__":
    main()
