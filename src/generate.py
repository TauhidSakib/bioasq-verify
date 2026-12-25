"""Generate BioASQ-style answers with local Ollama models, caching every call.

Each call is one line in outputs/<run>.jsonl, keyed by (qid, model, k, prompt, seed),
so an interrupted run resumes and evaluation never re-generates.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests
import yaml

from .data_load import ROOT, load_config, load_split
from .retrieve import top_k

OUT = ROOT / "outputs"


def ollama(model: str, prompt: str, cfg: dict, temperature: float, seed: int,
           fmt: str | None = "json", num_ctx: int | None = None) -> dict:
    opts = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx or cfg["generation"]["num_ctx"],
            "num_predict": cfg["generation"].get("max_tokens", 1024)}
    body = {"model": model, "prompt": prompt, "stream": False, "options": opts}
    if fmt:
        body["format"] = fmt
    t = time.time()
    for attempt in range(5):  # retry on timeouts, dropped connections and Ollama 5xx (same seed, same output)
        try:
            r = requests.post(f"{cfg['models']['ollama_url']}/api/generate", json=body, timeout=300)
            if r.status_code >= 500 and "token repeat limit" in r.text:
                # deterministic degenerate loop: retrying gives the same result; record as empty output
                return {"text": "", "latency_s": round(time.time() - t, 3), "prompt_tokens": None,
                        "output_tokens": None, "error": "token_repeat_limit"}
            if r.status_code >= 500:
                raise requests.ConnectionError(f"ollama {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 4:
                raise
            time.sleep(15 * (attempt + 1))
    j = r.json()
    out = {"text": j["response"], "latency_s": round(time.time() - t, 3),
           "prompt_tokens": j.get("prompt_eval_count"), "output_tokens": j.get("eval_count")}
    time.sleep(_cooldown())  # thermal pause; not counted in latency
    return out


def _cooldown() -> float:
    """Seconds to idle after each call. Re-read from config.yaml so it can be changed mid-run."""
    try:
        return float(yaml.safe_load((ROOT / "config.yaml").read_text())["generation"].get("cooldown_s", 0))
    except Exception:
        return 0.0


def context_tokens_estimate(text: str) -> int:
    return int(len(text.split()) * 1.5) + 600


def build_prompt(q: dict, snippets: list[str], version: str = "v1") -> str:
    tmpl = (ROOT / "prompts" / f"answer_{version}.txt").read_text()
    types = yaml.safe_load((ROOT / "prompts" / f"answer_{version}_types.yaml").read_text())
    t = types[q["type"]]
    if version in ("v1", "v2"):
        ctx = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(snippets))
    else:  # v3+: unnumbered bullets, so models do not cite snippet numbers
        ctx = "\n".join(f"- {s}" for s in snippets)
    return tmpl.format(snippets=ctx, qtype=q["type"], question=q["question"],
                       type_instruction=t["instruction"], json_keys=t["keys"])


def parse_answer(text: str, qtype: str) -> tuple[dict, bool]:
    """Parse model JSON. Returns (answer, parsed_ok); never raises."""
    try:
        j = json.loads(text)
        if not isinstance(j, dict):
            raise ValueError
    except (ValueError, json.JSONDecodeError):
        return {"ideal_answer": text.strip(), "exact_answer": None}, False
    ideal = j.get("ideal_answer", "")
    if isinstance(ideal, list):
        ideal = " ".join(map(str, ideal))
    exact = j.get("exact_answer")
    if qtype == "yesno" and isinstance(exact, str):
        exact = exact.strip().lower()
    if qtype in ("factoid", "list"):
        if isinstance(exact, str):
            exact = [exact]
        exact = [str(e).strip() for e in (exact or []) if str(e).strip()]
    return {"ideal_answer": str(ideal).strip(), "exact_answer": exact}, True


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r
    return cache


def run(split: str, model: str, k: int | None, run_name: str, prompt_version: str = "v1",
        temperature: float | None = None, seed: int | None = None, limit: int | None = None,
        types: list[str] | None = None) -> Path:
    cfg = load_config()
    temperature = cfg["generation"]["temperature"] if temperature is None else temperature
    seed = cfg["seed"] if seed is None else seed
    qs = load_split(split, cfg)
    if types:
        qs = [q for q in qs if q["type"] in types]
    qs = qs[:limit] if limit else qs
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{run_name}.jsonl"
    cache = load_cache(path)
    with open(path, "a") as f:
        for i, q in enumerate(qs):
            key = f"{q['id']}|{model}|k={k}|{prompt_version}|t={temperature}|s={seed}"
            if key in cache:
                continue
            snips = top_k(q["question"], q["snippets"], k)
            prompt = build_prompt(q, snips, prompt_version)
            # Fixed buckets: changing num_ctx makes Ollama reload the model, so keep few values.
            need = context_tokens_estimate(prompt)
            num_ctx = next(c for c in (cfg["generation"]["num_ctx"], 16384, 32768) if c >= need or c == 32768)
            res = ollama(model, prompt, cfg, temperature, seed, num_ctx=num_ctx)
            ans, ok = parse_answer(res["text"], q["type"])
            rec = {"key": key, "qid": q["id"], "split": split, "type": q["type"], "model": model, "k": k,
                   "prompt_version": prompt_version, "temperature": temperature, "seed": seed,
                   "n_snippets_used": len(snips), "snippets_used": snips, **ans, "parsed_ok": ok,
                   "raw": res["text"], "latency_s": res["latency_s"], "prompt_tokens": res["prompt_tokens"],
                   "output_tokens": res["output_tokens"], "num_ctx": num_ctx}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"[{run_name}] {i + 1}/{len(qs)}", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=None, help="top-k snippets; omit for all")
    ap.add_argument("--run", required=True)
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--types", nargs="*", default=None, help="only these question types")
    a = ap.parse_args()
    run(a.split, a.model, a.k, a.run, a.prompt, a.temperature, a.seed, a.limit, a.types)
