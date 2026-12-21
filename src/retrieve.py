"""Rank a question's gold snippets with BM25 (Okapi, k1=1.5, b=0.75).

Gold snippets in BioASQ are unordered, so "top-k snippets" (experiment B3) needs a
ranking. Scoring is done within each question's own snippet pool.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an the of in on at to for from by with and or not no is are was were be been
being this that these those it its as which what who whom whose how why when where does do did
can could should would may might will shall has have had than then there their they them""".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def bm25_rank(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Return indices of `docs` sorted by BM25 score (ties keep original order)."""
    if not docs:
        return []
    toks = [tokens(d) for d in docs]
    n = len(docs)
    avgdl = sum(len(t) for t in toks) / n or 1.0
    df = Counter(w for t in toks for w in set(t))
    q = tokens(query)
    scores = []
    for i, t in enumerate(toks):
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avgdl))
        scores.append((-s, i))
    return [i for _, i in sorted(scores)]


def top_k(question: str, snippets: list[str], k: int | None) -> list[str]:
    order = bm25_rank(question, snippets)
    if k is not None:
        order = order[:k]
    return [snippets[i] for i in order]
