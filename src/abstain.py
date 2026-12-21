"""M3: abstention for exact answers by sample agreement (in the spirit of self-consistency).

For each yes/no and factoid question we draw 4 samples (temperature 0.7, fixed seeds).
The answer is the most common normalised top-1 answer; agreement = its count (1-4).
Rule from AD-PipelineBot: answer only if >= 3 of 4 agree, else abstain.
Repeated for 3 disjoint seed sets; results are averaged over seed sets.
List questions are not included (agreement on sets needs a separate rule; not done).
"""
from __future__ import annotations

from collections import Counter

from .evaluate import norm


def top1(qtype: str, exact) -> str | None:
    if qtype == "yesno":
        return exact if exact in ("yes", "no") else None
    if isinstance(exact, list) and exact:
        return norm(exact[0]) or None
    return None


def vote(qtype: str, samples: list) -> tuple[str | None, int, str | None]:
    """Return (normalised answer, agreement count, surface form of the first sample with it)."""
    keys = [top1(qtype, s) for s in samples]
    c = Counter(k for k in keys if k is not None)
    if not c:
        return None, 0, None
    best = max(c.values())
    ans = next(k for k in keys if k is not None and c[k] == best)
    surface = next(s for s, k in zip(samples, keys) if k == ans)
    return ans, best, surface


def coverage_curve(rows: list[dict]) -> list[dict]:
    """rows: {agreement, correct}. For each minimum agreement a, coverage and selective accuracy."""
    out = []
    n = len(rows)
    for a in (1, 2, 3, 4):
        kept = [r for r in rows if r["agreement"] >= a]
        out.append({"min_agreement": a, "coverage": len(kept) / n if n else 0.0,
                    "selective_accuracy": sum(r["correct"] for r in kept) / len(kept) if kept else None,
                    "n_kept": len(kept)})
    return out
