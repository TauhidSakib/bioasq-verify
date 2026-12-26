"""Bespoke-MiniCheck-7B (Tang et al., 2024) as a free local support judge, via Ollama.

As in the MiniCheck paper, long evidence is split into chunks (~400 words, whole snippets
kept together where possible); a claim is supported if any chunk supports it.
Cached in outputs/<cache>.jsonl. Prompt format follows the Ollama model card:
"Document: ...\nClaim: ..." -> "Yes" / "No".
"""
from __future__ import annotations

import json

from .data_load import ROOT, load_config
from .generate import load_cache, ollama
from .retrieve import bm25_rank

MODEL = "bespoke-minicheck"
CHUNK_WORDS = 400


def chunks(snippets: list[str], claim: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Group snippets into chunks, most claim-relevant snippets first (BM25 vs the claim)."""
    order = bm25_rank(claim, snippets)
    out, cur, n = [], [], 0
    for i in order:
        w = len(snippets[i].split())
        if cur and n + w > max_words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(snippets[i])
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def judge(items: list[dict], cache_name: str, log_every: int = 100, max_chunks: int | None = None) -> dict[str, dict]:
    """items: claim_id, claim, snippets. Stops at the first supporting chunk."""
    cfg = load_config()
    path = ROOT / "outputs" / f"{cache_name}.jsonl"
    cache = load_cache(path)
    todo = [it for it in items if it["claim_id"] not in cache]
    with open(path, "a") as f:
        for n, it in enumerate(todo):
            cs = chunks(it["snippets"], it["claim"])[:max_chunks]
            votes, lat = [], 0.0
            for c in cs:
                res = ollama(MODEL, f"Document: {c}\nClaim: {it['claim']}", cfg, 0.0, cfg["seed"], fmt=None,
                             num_ctx=4096)
                lat += res["latency_s"]
                yes = res["text"].strip().lower().startswith("yes")
                votes.append(yes)
                if yes:
                    break
            rec = {"key": it["claim_id"], "claim_id": it["claim_id"], "supported": any(votes),
                   "n_chunks": len(cs), "chunks_checked": len(votes), "latency_s": round(lat, 2)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cache[it["claim_id"]] = rec
            if (n + 1) % log_every == 0:
                print(f"[{cache_name}] {n + 1}/{len(todo)}", flush=True)
    return {it["claim_id"]: cache[it["claim_id"]] for it in items}
