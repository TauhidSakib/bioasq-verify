"""Support judge for claims.

A claim is SUPPORTED (main judge, `quote+nli`) iff
  (a) an LLM returns a quote for it and code finds that quote in one of the snippets,
      exactly after normalisation (case, whitespace, punctuation) or with a fuzzy
      partial-match score >= 90 (rapidfuzz partial_ratio on normalised text), and
  (b) an NLI model says the quote, or the whole snippet containing it, entails the claim.

Other variants are computed for comparison and picked between on hand labels:
  quote_only, nli_span, nli_snippet, nli_any (NLI against every snippet, max).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from rapidfuzz import fuzz

from .data_load import ROOT

FUZZY_MIN = 90.0
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def normalise(s: str) -> str:
    return " ".join(_PUNCT.sub(" ", (s or "").lower()).split())


def match_quote(quote: str, snippets: list[str], fuzzy_min: float = FUZZY_MIN) -> dict:
    """Find `quote` in snippets. Returns {found, exact, score, snippet_idx}."""
    q = normalise(quote)
    if len(q.split()) < 3:  # too short to count as evidence
        return {"found": False, "exact": False, "score": 0.0, "snippet_idx": None}
    best = (0.0, None)
    for i, s in enumerate(snippets):
        ns = normalise(s)
        if q in ns:
            return {"found": True, "exact": True, "score": 100.0, "snippet_idx": i}
        sc = fuzz.partial_ratio(q, ns) if len(q) <= len(ns) else 0.0
        if sc > best[0]:
            best = (sc, i)
    ok = best[0] >= fuzzy_min
    return {"found": ok, "exact": False, "score": float(best[0]), "snippet_idx": best[1] if ok else None}


# ---------------- LLM quote step ----------------

def quote_prompt(claim: str, snippets: list[str], version: str = "v1") -> str:
    tmpl = (ROOT / "prompts" / f"quote_{version}.txt").read_text()
    return tmpl.format(snippets="\n".join(f"- {s}" for s in snippets), claim=claim)


def parse_quote(text: str) -> str:
    try:
        j = json.loads(text)
        q = j.get("quote", "") if isinstance(j, dict) else ""
        return q if isinstance(q, str) else ""
    except (ValueError, json.JSONDecodeError):
        return ""


# ---------------- NLI ----------------

class NLI:
    def __init__(self, name: str, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]

    def entail_probs(self, premises: list[str], hypotheses: list[str], batch: int = 16) -> list[float]:
        out = []
        for i in range(0, len(premises), batch):
            enc = self.tok(premises[i:i + batch], hypotheses[i:i + batch], truncation="longest_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                p = self.torch.softmax(self.model(**enc).logits.float(), -1)[:, self.ent]
            out += p.cpu().tolist()
        return out


@lru_cache(maxsize=1)
def get_nli(name: str) -> NLI:
    return NLI(name)


# ---------------- runner ----------------

def judge_claims(items: list[dict], cfg: dict, out_name: str, judge_model: str, quote_version: str = "v1",
                 with_nli_any: bool = False, log_every: int = 50) -> list[dict]:
    """items: dicts with claim_id, claim, snippets. Cached in outputs/<out_name>.jsonl.

    Stores every raw signal so any judge variant can be computed later without re-running.
    """
    from .generate import load_cache, ollama

    path = ROOT / "outputs" / f"{out_name}.jsonl"
    cache = load_cache(path)
    nli = get_nli(cfg["models"]["nli"])
    todo = [it for it in items if f"{it['claim_id']}|{judge_model}|{quote_version}|any={with_nli_any}" not in cache]
    with open(path, "a") as f:
        for n, it in enumerate(todo):
            key = f"{it['claim_id']}|{judge_model}|{quote_version}|any={with_nli_any}"
            res = ollama(judge_model, quote_prompt(it["claim"], it["snippets"], quote_version), cfg,
                         temperature=0.0, seed=cfg["seed"],
                         num_ctx=8192 if len(" ".join(it["snippets"]).split()) < 4000 else 16384)
            quote = parse_quote(res["text"])
            m = match_quote(quote, it["snippets"])
            prem, hyp = [], []
            if m["found"]:
                prem += [quote, it["snippets"][m["snippet_idx"]]]
                hyp += [it["claim"]] * 2
            if with_nli_any:
                prem += it["snippets"]
                hyp += [it["claim"]] * len(it["snippets"])
            probs = nli.entail_probs(prem, hyp) if prem else []
            rec = {"key": key, "claim_id": it["claim_id"], "claim": it["claim"], "quote": quote,
                   "match": m, "p_span": probs[0] if m["found"] else None,
                   "p_snippet": probs[1] if m["found"] else None,
                   "p_any": max(probs[2 if m["found"] else 0:]) if with_nli_any and it["snippets"] else None,
                   "judge_latency_s": res["latency_s"]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cache[key] = rec
            if (n + 1) % log_every == 0:
                print(f"[{out_name}] judged {n + 1}/{len(todo)}", flush=True)
    return [cache[f"{it['claim_id']}|{judge_model}|{quote_version}|any={with_nli_any}"] for it in items]


def decide(rec: dict, variant: str = "quote+nli_span", thr: float = 0.5) -> bool:
    """Supported? under a judge variant."""
    found = rec["match"]["found"]
    if variant == "quote_only":
        return found
    if variant == "quote+nli_span":
        return found and rec["p_span"] >= thr
    if variant == "quote+nli_snippet":
        return found and rec["p_snippet"] >= thr
    if variant == "quote+nli_either":
        return found and max(rec["p_span"], rec["p_snippet"]) >= thr
    if variant == "nli_any":
        return rec["p_any"] is not None and rec["p_any"] >= thr
    raise ValueError(variant)
