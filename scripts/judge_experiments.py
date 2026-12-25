"""Judge fixes tried after poor agreement of quote+NLI with hand labels (dev claims only).

A: LLM verdict + verified quote  (prompts/verdict_v1.txt)
B: NLI with premise = top-5 BM25 snippets concatenated
Caches to outputs/judgexp_*.jsonl; prints agreement on half A, half B and all.
"""
import csv
import json
import random
import sys

sys.path.insert(0, ".")
from src.data_load import ROOT, load_config  # noqa: E402
from src.generate import load_cache, ollama  # noqa: E402
from src.judge_agreement import agreement, load_labels  # noqa: E402
from src.retrieve import top_k  # noqa: E402
from src.verify import get_nli, match_quote  # noqa: E402

cfg = load_config()
labels = load_labels()
rows = {r["claim_id"]: r for r in csv.DictReader(open(ROOT / "annotation" / "claims_to_label.csv"))}
items = []
for cid, r in rows.items():
    snips = [s[2:] if s.startswith("- ") else s for s in r["snippets"].split("\n\n")]
    items.append({"claim_id": cid, "claim": r["claim"], "question": r["question"], "snippets": snips})

clear = sorted(c for c, lab in labels.items() if lab != "unclear")
sh = clear[:]
random.Random(cfg["seed"]).shuffle(sh)
A, B = set(sh[: len(sh) // 2]), set(sh[len(sh) // 2:])
tmpl = (ROOT / "prompts" / "verdict_v1.txt").read_text()

res = {}
for model in ["gemma2:9b", "qwen2.5:7b"]:
    path = ROOT / "outputs" / f"judgexp_verdict_{model.split(':')[0]}.jsonl"
    cache = load_cache(path)
    with open(path, "a") as f:
        for it in items:
            if it["claim_id"] in cache:
                continue
            p = tmpl.format(snippets="\n".join(f"- {s}" for s in it["snippets"]), claim=it["claim"])
            out = ollama(model, p, cfg, 0.0, cfg["seed"], num_ctx=8192 if len(p.split()) < 4000 else 16384)
            try:
                j = json.loads(out["text"])
            except Exception:
                j = {}
            v = str(j.get("verdict", "")).strip().lower()
            q = j.get("quote", "") if isinstance(j.get("quote", ""), str) else ""
            rec = {"key": it["claim_id"], "verdict": v, "quote": q, "match": match_quote(q, it["snippets"])}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cache[it["claim_id"]] = rec
    res[f"A_verdict_{model}"] = {c: cache[c]["verdict"] == "supported" for c in clear}
    res[f"A_verdict+quote_{model}"] = {c: cache[c]["verdict"] == "supported" and cache[c]["match"]["found"] for c in clear}

nli = get_nli(cfg["models"]["nli"])
by = {it["claim_id"]: it for it in items}
prem = [" ".join(top_k(by[c]["question"] + " " + by[c]["claim"], by[c]["snippets"], 5)) for c in clear]
probs = dict(zip(clear, nli.entail_probs(prem, [by[c]["claim"] for c in clear], batch=8)))
for t in [0.1, 0.3, 0.5]:
    res[f"B_nli_top5concat@{t}"] = {c: probs[c] >= t for c in clear}

out = {}
for name, pred in res.items():
    out[name] = {part: agreement([pred[c] for c in ids], [labels[c] == "supported" for c in ids])
                 for part, ids in [("A", sorted(A)), ("B", sorted(B)), ("all", clear)]}
(ROOT / "results" / "judge_experiments.json").write_text(json.dumps(out, indent=2))
print(f"{'judge':34s} kappaA kappaB kappaAll accAll unsupP unsupR judgeSup")
for n, o in out.items():
    a = o["all"]
    print(f"{n:34s} {o['A']['kappa']:.3f}  {o['B']['kappa']:.3f}  {a['kappa']:.3f}   {a['accuracy']:.3f}  "
          f"{a['unsup_precision']:.3f}  {a['unsup_recall']:.3f}  {a['judge_support_rate']:.3f}")
