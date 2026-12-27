"""Distilled open judge: DeBERTa-v3-large NLI fine-tuned on the EVAL judge's verdicts (Claude Haiku).

Why: the EVAL and FILTER judges are Claude models called through a subscription, so a reader cannot
rerun them for free. This judge is open weights, runs locally and is deterministic. It is trained only
on claims from the 'jtrain' questions (older BioASQ questions, disjoint from dev and test), labelled by
the EVAL judge (claude-haiku-5-5, prompt verdict_v1). It copies the evaluator, not the FILTER judge
(Sonnet) used inside M1/M2, so using it to re-score the systems is not circular with the filtering. Its threshold is chosen on human-label half A,
and it is reported on half B, the same protocol as every other judge here.

Usage:
  python -m src.open_judge label      # EVAL-judge (Haiku) labels for the jtrain claims (cached)
  python -m src.open_judge train      # fine-tune, writes models/open_judge/ (gitignored)
  python -m src.open_judge backtest   # agreement with the human labels -> results/judge_backtest.json
"""
from __future__ import annotations

import json
import random
import sys

from .data_load import ROOT, load_config
from .retrieve import top_k

BASE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
OUT_DIR = ROOT / "models" / "open_judge"
JTRAIN_RUNS = ["jtrain_b1_llama3_v3"]
LABEL_CACHE = "judge_claude_jtrain_eval"
MAX_PREMISE_WORDS = 250
MAX_LEN = 384


def premise(claim: str, snippets: list[str]) -> str:
    """Snippets ranked by BM25 against the claim, added until about MAX_PREMISE_WORDS words."""
    out, n = [], 0
    for s in top_k(claim, snippets, None):
        w = len(s.split())
        if out and n + w > MAX_PREMISE_WORDS:
            break
        out.append(s)
        n += w
    return " ".join(out)


def jtrain_items() -> dict[str, dict]:
    from .pipeline import claim_items
    from .score_runs import load_run
    items = {}
    for run in JTRAIN_RUNS:
        if not (ROOT / "outputs" / f"{run}.jsonl").exists():
            continue
        for r in load_run(run):
            for it in claim_items(r):
                items[it["claim_id"]] = it
    return items


DEV_RUNS = ["dev_b1_llama_v3", "dev_b1_qwen_v3", "dev_b1_mistral_v3", "dev_b2_ensemble_v3", "dev_m2_llama3",
            "dev_m2_ensemble"]


def dev_extra_items() -> dict[str, dict]:
    from .judge_agreement import load_labels
    from .pipeline import claim_items
    from .score_runs import load_run
    human_q = {c.split("|")[0] for c in load_labels()}
    items = {}
    for run in DEV_RUNS:
        for r in load_run(run):
            if r["qid"] in human_q:
                continue
            for it in claim_items(r):
                items[it["claim_id"]] = it
    return items


def label() -> None:
    from .claude_judge import judge_verdicts
    spec = load_config()["judges"]["eval"]
    items = jtrain_items()
    print(f"jtrain claims: {len(items)}", flush=True)
    out = judge_verdicts(list(items.values()), LABEL_CACHE, model=spec["model"], workers=3, log_every=100)
    n_sup = sum(v["verdict"] == "supported" for v in out.values())
    print(f"LABEL_DONE n={len(out)} supported={n_sup}", flush=True)


def _device():
    import torch
    import os
    d = os.environ.get("OPEN_JUDGE_DEVICE")
    if d:
        return torch.device(d)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train(epochs: int = 2, lr: float = 1e-5, batch: int = 1, accum: int = 16, limit: int | None = None) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from .generate import load_cache
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    items = jtrain_items()
    labs = load_cache(ROOT / "outputs" / f"{LABEL_CACHE}.jsonl")
    data = [(premise(it["claim"], it["snippets"]), it["claim"], labs[c]["verdict"] == "supported", c)
            for c, it in items.items() if c in labs]
    # Plus dev claims the EVAL judge already labelled, from dev questions with NO human-labelled claim
    # (so no human-labelled question, and no claim of one, is ever seen in training).
    extra = dev_extra_items()
    ev = load_cache(ROOT / "outputs" / "judge_claude_eval.jsonl")
    data += [(premise(it["claim"], it["snippets"]), it["claim"], ev[c]["verdict"] == "supported", c)
             for c, it in extra.items() if c in ev and c not in items]
    data = data[:limit]
    qids = sorted({d[3].split("|")[0] for d in data})
    random.Random(cfg["seed"]).shuffle(qids)
    val_q = set(qids[: len(qids) // 10])
    tr = [d for d in data if d[3].split("|")[0] not in val_q]
    va = [d for d in data if d[3].split("|")[0] in val_q]
    n_neg = sum(not d[2] for d in tr)
    print(f"train {len(tr)} (not supported {n_neg}), val {len(va)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    # float32: the checkpoint loads as float16 by default, and float16 training gave NaN losses.
    model = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32)
    # Train only the top half of the encoder (+ head): fits in GPU memory shared with other workloads.
    n_layers = model.config.num_hidden_layers
    for name, prm in model.named_parameters():
        if "embeddings" in name or any(f"layer.{i}." in name for i in range(n_layers // 2)):
            prm.requires_grad = False
    l2i = {k.lower(): v for k, v in model.config.label2id.items()}
    ent, neu = l2i["entailment"], l2i.get("neutral", l2i.get("not_entailment"))
    dev = _device()
    model.gradient_checkpointing_enable()  # fits in GPU memory shared with other workloads (batch 1)
    model.to(dev)
    # Class weights: not-supported claims are rare; weight them by the inverse class frequency.
    w = torch.ones(model.config.num_labels)
    w[neu] = (len(tr) - n_neg) / max(n_neg, 1)
    lossf = torch.nn.CrossEntropyLoss(weight=w.to(dev))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.01)
    steps = epochs * (len(tr) // (batch * accum) + 1)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    def probs(rows):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 8):
                b = rows[i:i + 8]
                enc = tok([r[0] for r in b], [r[1] for r in b], truncation="longest_first", max_length=MAX_LEN,
                          padding=True, return_tensors="pt").to(dev)
                lg = model(**enc).logits.float()
                p = torch.softmax(lg[:, [ent, neu]], -1)[:, 0]
                out += p.cpu().tolist()
        model.train()
        return np.array(out)

    best, log = -1.0, []
    model.train()
    for ep in range(epochs):
        random.Random(cfg["seed"] + ep).shuffle(tr)
        for i in range(0, len(tr), batch):
            b = tr[i:i + batch]
            enc = tok([r[0] for r in b], [r[1] for r in b], truncation="longest_first", max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            y = torch.tensor([ent if r[2] else neu for r in b], device=dev)
            loss = lossf(model(**enc).logits.float(), y) / accum
            loss.backward()
            if (i // batch + 1) % accum == 0 or i + batch >= len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad()
            if (i // batch) % 50 == 0:
                print(f"ep {ep} step {i // batch}/{len(tr) // batch} loss {loss.item() * accum:.3f}", flush=True)
        p = probs(va)
        yv = np.array([r[2] for r in va])
        from .judge_agreement import agreement
        k = max(agreement(list(p >= t), list(yv))["kappa"] for t in np.arange(0.1, 0.95, 0.05))
        log.append({"epoch": ep, "val_best_kappa_vs_eval_judge": float(k)})
        print(f"epoch {ep}: val kappa vs EVAL judge (best thr) {k:.3f}", flush=True)
        if k > best:
            best = k
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)
    meta = {"base": BASE, "n_train": len(tr), "n_from_dev_without_human_labels": sum("|" in d[3] and d[3] in extra for d in tr), "n_train_not_supported": n_neg, "n_val": len(va),
            "epochs": epochs, "lr": lr, "trained_layers": "top half of encoder + head", "dtype": "float32", "batch": batch * accum, "max_len": MAX_LEN,
            "max_premise_words": MAX_PREMISE_WORDS, "label_judge": cfg["judges"]["eval"]["model"],
            "log": log}
    (ROOT / "results" / "open_judge_train.json").write_text(json.dumps(meta, indent=2))
    print("TRAIN_DONE", json.dumps(meta), flush=True)


class _Scorer:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(OUT_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(_device()).eval()
        l2i = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.idx = [l2i["entailment"], l2i.get("neutral", l2i.get("not_entailment"))]

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), 8):
                b = pairs[i:i + 8]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="longest_first",
                               max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.model.device)
                lg = self.model(**enc).logits.float()
                out += self.torch.softmax(lg[:, self.idx], -1)[:, 0].cpu().tolist()
        return out


def judge(items: list[dict], cache: str, log_every: int = 500) -> dict[str, float]:
    """claim_id -> p(supported), cached in outputs/<cache>.jsonl."""
    from .generate import load_cache
    path = ROOT / "outputs" / f"{cache}.jsonl"
    c = load_cache(path)
    todo = [it for it in {it["claim_id"]: it for it in items}.values() if it["claim_id"] not in c]
    if todo:
        sc = _Scorer()
        with open(path, "a") as f:
            for i in range(0, len(todo), 64):
                b = todo[i:i + 64]
                ps = sc([(premise(it["claim"], it["snippets"]), it["claim"]) for it in b])
                for it, p in zip(b, ps):
                    rec = {"key": it["claim_id"], "p_support": p}
                    f.write(json.dumps(rec) + "\n")
                    c[it["claim_id"]] = rec
                f.flush()
                if (i // 64) % max(1, log_every // 64) == 0:
                    print(f"[{cache}] {i + len(b)}/{len(todo)}", flush=True)
    return {it["claim_id"]: c[it["claim_id"]]["p_support"] for it in items}


def backtest() -> None:
    import numpy as np
    from .judge_agreement import agreement, load_labels
    from .pipeline import claim_items
    from .score_runs import load_run
    cfg = load_config()
    labels = load_labels()
    meta = [json.loads(l) for l in open(ROOT / "annotation" / "sample_meta.jsonl")]
    recs = {}
    for run in {m["run"] for m in meta}:
        for r in load_run(run):
            recs[(run, r["qid"])] = r
    items = {}
    for m in meta:
        for c in claim_items(recs[(m["run"], m["qid"])]):
            if c["claim_id"] == m["claim_id"]:
                items[c["claim_id"]] = c
    clear = sorted(c for c, lab in labels.items() if lab != "unclear")
    sh = clear[:]
    random.Random(cfg["seed"]).shuffle(sh)
    A, B = sh[: len(sh) // 2], sh[len(sh) // 2:]
    p = judge(list(items.values()), "judge_open_human")
    grid = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    thr = max(grid, key=lambda t: agreement([p[c] >= t for c in A], [labels[c] == "supported" for c in A])["kappa"])
    res = {part: agreement([p[c] >= thr for c in ids], [labels[c] == "supported" for c in ids])
           for part, ids in [("A", A), ("B", B), ("all", clear)]}
    gold = np.array([labels[c] == "supported" for c in clear])
    pred = np.array([p[c] >= thr for c in clear])
    rng = np.random.default_rng(cfg["seed"])
    ks = []
    for idx in rng.integers(0, len(clear), size=(2000, len(clear))):
        ks.append(agreement(list(pred[idx]), list(gold[idx]))["kappa"])
    res["kappa_ci"] = [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]
    res["thr"] = thr
    res["cost"] = {"total_usd": 0.0, "usd_per_claim": 0.0}
    path = ROOT / "results" / "judge_backtest.json"
    allr = json.loads(path.read_text())
    allr["open_deberta_distilled"] = res
    path.write_text(json.dumps(allr, indent=2))
    print(f"open judge thr {thr}: kappa A {res['A']['kappa']:.3f} B {res['B']['kappa']:.3f} "
          f"all {res['all']['kappa']:.3f} {res['kappa_ci']} acc {res['all']['accuracy']:.3f} "
          f"unsupR {res['all']['unsup_recall']:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train" and len(sys.argv) > 2:   # smoke test: python -m src.open_judge train 40
        train(epochs=1, limit=int(sys.argv[2]))
    else:
        {"label": label, "train": train, "backtest": backtest}[sys.argv[1]]()
