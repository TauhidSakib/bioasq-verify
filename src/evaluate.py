"""Metrics: ROUGE-2 / ROUGE-SU4 for ideal answers; BioASQ exact-answer metrics.

ROUGE is our own re-implementation (lowercase, alphanumeric tokens, no stemming, no
stop-word removal). With several gold ideal answers we take the max F1 over references.
Numbers are therefore comparable across our systems, not to the official BioASQ leaderboard.

Also reported: ROUGE-2 / ROUGE-SU4 from `rouge-metric` (a Python port of ROUGE-1.5.5) with ROUGE-1.5.5
defaults: scores averaged over reference answers (-f A), no stemming, no stop-word removal, skip gap 4
with unigrams (SU4). BioASQ's own ideal-answer ROUGE script is not public (its evaluation repo notes that
ideal answers are scored separately with a "Rouge.py"), so this is the standard reference, not the
exact official setup.
"""
from __future__ import annotations

import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")


def toks(text: str) -> list[str]:
    return TOKEN.findall((text or "").lower())


def ngrams(t: list[str], n: int) -> Counter:
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def skip_bigrams(t: list[str], max_gap: int = 4) -> Counter:
    """Skip-bigrams with at most `max_gap` words between them, plus unigrams (the 'U' in SU4)."""
    c = Counter((w,) for w in t)
    for i in range(len(t)):
        for j in range(i + 1, min(i + max_gap + 2, len(t))):
            c[(t[i], t[j])] += 1
    return c


def _f1(cand: Counter, ref: Counter) -> float:
    overlap = sum((cand & ref).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / sum(cand.values()), overlap / sum(ref.values())
    return 2 * p * r / (p + r)


def rouge2(cand: str, refs: list[str]) -> float:
    c = ngrams(toks(cand), 2)
    return max((_f1(c, ngrams(toks(r), 2)) for r in refs), default=0.0)


def rouge_su4(cand: str, refs: list[str]) -> float:
    c = skip_bigrams(toks(cand))
    return max((_f1(c, skip_bigrams(toks(r))) for r in refs), default=0.0)


# ---------- exact answers ----------

_R155 = None


def rouge155(cand: str, refs: list[str]) -> dict:
    """ROUGE-1.5.5-style ROUGE-2 and ROUGE-SU4 (F1 and recall) via rouge-metric; see module docstring."""
    global _R155
    if _R155 is None:
        from rouge_metric import PyRouge
        _R155 = PyRouge(rouge_n=(2,), rouge_l=False, rouge_su=True, skip_gap=4, multi_ref_mode="average")
    refs = [r for r in refs if toks(r)]
    if not toks(cand) or not refs:
        return {"r155_2_f": 0.0, "r155_2_r": 0.0, "r155_su4_f": 0.0, "r155_su4_r": 0.0}
    sc = _R155.evaluate_tokenized([[toks(cand)]], [[[toks(r)] for r in refs]])
    return {"r155_2_f": sc["rouge-2"]["f"], "r155_2_r": sc["rouge-2"]["r"],
            "r155_su4_f": sc["rouge-su4"]["f"], "r155_su4_r": sc["rouge-su4"]["r"]}


def norm(s: str) -> str:
    return " ".join(toks(s))


def gold_synsets(exact) -> list[set[str]]:
    """BioASQ factoid/list gold: list of strings or list of lists of synonyms -> list of sets."""
    if exact is None:
        return []
    if isinstance(exact, str):
        exact = [exact]
    out = []
    for e in exact:
        syns = e if isinstance(e, list) else [e]
        s = {norm(x) for x in syns if norm(x)}
        if s:
            out.append(s)
    return out


def factoid_scores(pred: list[str] | None, gold) -> dict:
    """strict (top-1), lenient (any of top-5), reciprocal rank. Gold synsets are pooled."""
    gold_all = set().union(*gold_synsets(gold)) if gold_synsets(gold) else set()
    pred = [norm(p) for p in (pred or [])][:5]
    rr = 0.0
    for i, p in enumerate(pred):
        if p in gold_all:
            rr = 1 / (i + 1)
            break
    return {"strict": float(bool(pred) and pred[0] in gold_all), "lenient": float(rr > 0), "rr": rr}


def list_scores(pred: list[str] | None, gold) -> dict:
    gs = gold_synsets(gold)
    pred = list(dict.fromkeys(norm(p) for p in (pred or []) if norm(p)))
    matched_gold, tp = set(), 0
    for p in pred:
        for gi, g in enumerate(gs):
            if gi not in matched_gold and p in g:
                matched_gold.add(gi)
                tp += 1
                break
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gs) if gs else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def yesno_macro_f1(preds: list, golds: list, labels=("yes", "no")) -> float:
    f1s = []
    for lab in labels:
        tp = sum(p == lab and g == lab for p, g in zip(preds, golds))
        fp = sum(p == lab and g != lab for p, g in zip(preds, golds))
        fn = sum(p != lab and g == lab for p, g in zip(preds, golds))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def per_question(rec: dict, q: dict) -> dict:
    """All per-question scores for one generated record against its gold question."""
    out = {"qid": q["id"], "type": q["type"],
           "rouge2": rouge2(rec["ideal_answer"], q["ideal_answers"]),
           "rouge_su4": rouge_su4(rec["ideal_answer"], q["ideal_answers"]),
           "words": len(rec["ideal_answer"].split()), "latency_s": rec.get("latency_s", 0.0),
           **rouge155(rec["ideal_answer"], q["ideal_answers"])}
    if q["type"] == "yesno":
        gold = q["exact_answer"].lower() if isinstance(q["exact_answer"], str) else q["exact_answer"]
        out.update(yn_pred=rec["exact_answer"], yn_gold=gold, yn_correct=float(rec["exact_answer"] == gold))
    elif q["type"] == "factoid":
        out.update(factoid_scores(rec["exact_answer"], q["exact_answer"]))
    elif q["type"] == "list":
        out.update({f"list_{k}": v for k, v in list_scores(rec["exact_answer"], q["exact_answer"]).items()})
    return out
