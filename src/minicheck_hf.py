"""MiniCheck-Flan-T5-Large (Tang et al., 2024) as a free local support judge, on Apple MPS / CUDA / CPU.

Follows the reference inference code shipped with the model (minicheck_web/inference.py):
input "predict: " + chunk + "</s>" + claim, a single decoder step, softmax over token ids [3, 209]
("0"/"1"); support probability = max over chunks of ~500 words. Chunks keep snippets whole.
Cached in outputs/<cache>.jsonl (support probability per claim; threshold applied at read time).
"""
from __future__ import annotations

import json

from .data_load import ROOT
from .generate import load_cache

MODEL_ID = "lytang/MiniCheck-Flan-T5-Large"
CHUNK_WORDS = 500
_model = {}


def _load():
    if not _model:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import os
        dev = os.environ.get("MINICHECK_DEVICE") or (
            "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        m = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(dev).eval()
        _model.update(tok=tok, model=m, dev=dev)
    return _model


def chunks(snippets: list[str], max_words: int = CHUNK_WORDS) -> list[str]:
    out, cur, n = [], [], 0
    for s in snippets:
        w = len(s.split())
        if cur and n + w > max_words:
            out.append("\n".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append("\n".join(cur))
    return out or [""]


def support_prob(snippets: list[str], claim: str, batch_size: int = 1) -> float:
    import torch
    m = _load()
    tok, model = m["tok"], m["model"]
    texts = ["predict: " + tok.eos_token.join([c, claim]) for c in chunks(snippets)]
    best = 0.0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], max_length=2048, truncation=True, padding=True, return_tensors="pt").to(m["dev"])
        dec = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=m["dev"])
        with torch.no_grad():
            logits = model(**enc, decoder_input_ids=dec).logits.squeeze(1)
        p = torch.softmax(logits[:, torch.tensor([3, 209])].float(), dim=-1)[:, 1]
        best = max(best, float(p.max().cpu()))
    return best


def judge(items: list[dict], cache_name: str, log_every: int = 200) -> dict[str, dict]:
    path = ROOT / "outputs" / f"{cache_name}.jsonl"
    cache = load_cache(path)
    todo = [it for it in items if it["claim_id"] not in cache]
    with open(path, "a") as f:
        for n, it in enumerate(todo):
            rec = {"key": it["claim_id"], "claim_id": it["claim_id"], "p_support": support_prob(it["snippets"], it["claim"])}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cache[it["claim_id"]] = rec
            if (n + 1) % log_every == 0:
                print(f"[{cache_name}] {n + 1}/{len(todo)}", flush=True)
    return {it["claim_id"]: cache[it["claim_id"]] for it in items}
