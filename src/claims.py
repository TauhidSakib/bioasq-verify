"""Split an ideal answer into claims.

Unit = sentence. We do not split compound sentences into atomic facts with an LLM
(planned as optional; not done, to keep the judge deterministic and cheap). The
sentence splitter protects common biomedical abbreviations and decimals.
"""
from __future__ import annotations

import re

ABBREV = ["e.g.", "i.e.", "et al.", "vs.", "approx.", "Fig.", "fig.", "No.", "no.", "Dr.", "ca.", "spp.",
          "sp.", "cf.", "resp.", "incl.", "min.", "max.", "Inc.", "Ltd.", "St.", "U.S.", "U.K."]
_PH = "\u0000"


def split_sentences(text: str) -> list[str]:
    t = " ".join((text or "").split())
    if not t:
        return []
    for a in ABBREV:
        t = t.replace(a, a.replace(".", _PH))
    t = re.sub(r"(\d)\.(\d)", lambda m: m.group(1) + _PH + m.group(2), t)
    t = re.sub(r"\b([A-Z])\.(?=\s?[A-Z]\.)", lambda m: m.group(1) + _PH, t)  # initials like "J. K."
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", t)
    return [p.replace(_PH, ".").strip() for p in parts if p.strip()]


# Sentences that state a decision only ("Yes." / "No.") are not checkable claims.
_DECISION = re.compile(r"^(yes|no)[.,!]?$", re.I)


def split_claims(answer: str) -> list[str]:
    out = []
    for s in split_sentences(answer):
        if _DECISION.match(s.strip()):
            continue
        # "Yes, X does Y." -> keep the content after the decision word
        s2 = re.sub(r"^(yes|no)\s*[,.;:]\s*", "", s, flags=re.I)
        if len(s2.split()) >= 3:
            out.append(s2[0].upper() + s2[1:] if s2 else s2)
    return out


def join_claims(claims: list[str]) -> str:
    return " ".join(c if c.rstrip().endswith((".", "!", "?")) else c.rstrip() + "." for c in claims)
