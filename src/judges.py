"""One interface over the support judges: judge(items) -> {claim_id: bool}.

items: dicts with claim_id, claim, snippets. Every backend caches to outputs/<cache>.jsonl.
Specs (dicts, see config.yaml `judges`):
  {"kind": "minicheck", "cache": ...}                       local Bespoke-MiniCheck-7B via Ollama
  {"kind": "claude", "model": ..., "cache": ...}           Claude via local CLI, verdict_v1, per claim
  {"kind": "open", "thr": ..., "cache": ...}               distilled open judge (src/open_judge.py), local
  {"kind": "quote_nli", "model": ..., "variant": ..., "thr": ..., "cache": ...}   first judge (kept for history)
"""
from __future__ import annotations

from .data_load import load_config


def run_judge(spec: dict, items: list[dict], log_every: int = 200) -> dict[str, bool]:
    if not items:
        return {}
    kind = spec["kind"]
    if kind == "minicheck":
        from .minicheck import judge
        out = judge(items, spec["cache"], log_every=log_every)
        return {k: v["supported"] for k, v in out.items()}
    if kind == "claude":
        from .claude_judge import judge_verdicts
        out = judge_verdicts(items, spec["cache"], model=spec["model"], workers=spec.get("workers", 4),
                             log_every=log_every)
        return {k: v["verdict"] == "supported" for k, v in out.items()}
    if kind == "open":
        from .open_judge import judge
        thr = spec.get("thr")
        if thr is None:
            import json
            from .data_load import ROOT
            thr = json.loads((ROOT / "results" / "judge_backtest.json").read_text())["open_deberta_distilled"]["thr"]
        return {k: p >= thr for k, p in judge(items, spec["cache"], log_every=log_every).items()}
    if kind == "quote_nli":
        from .verify import decide, judge_claims
        js = judge_claims(items, load_config(), spec["cache"], spec["model"], log_every=log_every)
        return {it["claim_id"]: decide(j, spec["variant"], spec["thr"]) for it, j in zip(items, js)}
    raise ValueError(f"unknown judge kind {kind}")


def judge_cost(spec: dict, claim_ids: set[str] | None = None) -> float:
    """Logged list-price cost (USD) of the cached calls; 0 for local judges."""
    if spec["kind"] != "claude":
        return 0.0
    import json
    from .data_load import ROOT
    p = ROOT / "outputs" / f"{spec['cache']}.jsonl"
    tot = 0.0
    for line in open(p):
        r = json.loads(line)
        if claim_ids is None or r.get("claim_id", r.get("key")) in claim_ids:
            tot += r.get("cost_usd") or 0
    return tot
