"""B2 ensemble of open models, in the spirit of Galat & Molla-Aliod (2025).

Their system merges candidates with an LLM synthesis step. We use a simple,
fully specified rule instead:
- yes/no: majority vote over models; ties broken by the first model in config order.
- factoid: Borda count over each model's ranked candidates (5 points for rank 1 ... 1 for
  rank 5), on normalised strings; ties broken by first appearance.
- list: keep an item if at least ceil(n_models/2) models list it (normalised match).
- ideal answer: the medoid candidate, i.e. the one with the highest mean ROUGE-SU4 F1
  against the other models' candidates (minimum Bayes risk selection).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .evaluate import norm, rouge_su4


def vote_yesno(preds: list) -> str | None:
    valid = [p for p in preds if p in ("yes", "no")]
    if not valid:
        return None
    c = Counter(valid)
    best = max(c.values())
    return next(p for p in valid if c[p] == best)


def borda_factoid(ranked: list[list[str]], depth: int = 5) -> list[str]:
    score, first, surface = defaultdict(float), {}, {}
    order = 0
    for cands in ranked:
        for r, c in enumerate((cands or [])[:depth]):
            n = norm(c)
            if not n:
                continue
            score[n] += depth - r
            if n not in first:
                first[n], surface[n] = order, c
                order += 1
    return [surface[n] for n in sorted(score, key=lambda n: (-score[n], first[n]))][:depth]


def vote_list(lists: list[list[str]]) -> list[str]:
    need = math.ceil(len(lists) / 2)
    count, surface, first = Counter(), {}, {}
    order = 0
    for items in lists:
        for it in dict.fromkeys(norm(x) for x in (items or []) if norm(x)):
            count[it] += 1
        for x in items or []:
            n = norm(x)
            if n and n not in surface:
                surface[n], first[n] = x, order
                order += 1
    return [surface[n] for n in sorted(count, key=lambda n: first[n]) if count[n] >= need]


def medoid(texts: list[str]) -> int:
    """Index of the candidate with highest mean ROUGE-SU4 F1 to the others."""
    if len(texts) == 1:
        return 0
    best, best_i = -1.0, 0
    for i, t in enumerate(texts):
        s = sum(rouge_su4(t, [o]) for j, o in enumerate(texts) if j != i) / (len(texts) - 1)
        if s > best:
            best, best_i = s, i
    return best_i


def combine(records: list[dict]) -> dict:
    """Combine one question's records (one per model, config order) into an ensemble record."""
    qtype = records[0]["type"]
    i = medoid([r["ideal_answer"] for r in records])
    out = {"qid": records[0]["qid"], "type": qtype, "model": "ensemble",
           "ideal_answer": records[i]["ideal_answer"], "ideal_from": records[i]["model"],
           "snippets_used": records[i]["snippets_used"],
           "latency_s": sum(r["latency_s"] for r in records)}
    ex = [r["exact_answer"] for r in records]
    out["exact_answer"] = {"yesno": vote_yesno, "factoid": borda_factoid, "list": vote_list}.get(
        qtype, lambda _: None)(ex)
    return out
