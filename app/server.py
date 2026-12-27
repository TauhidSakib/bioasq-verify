"""Local live-check server: serves site/ and a streaming /api/check.

    make app      (or: .venv/bin/python -m app.server --port 8790)

Pipeline per request, with the paper's code and prompts:
  generate (Ollama, prompt answer_v3, greedy) -> split_claims -> verdict_v1 per claim (Claude CLI)
  -> M1 drop and M2k rewrite-keep-if-empty (rewrite_v1 with the generator, rewrite re-judged).
Binds to 127.0.0.1 only. Requests must be same-origin JSON; inputs are size-limited.
Caches go to outputs/demo_*.jsonl (gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

from src.claims import join_claims, split_claims
from src.claude_judge import call, claude_bin, parse_json
from src.data_load import ROOT, load_config
from src.generate import build_prompt, load_cache, ollama, parse_answer
from src.pipeline import FALLBACK, _with_decision, hash_text, rewrite
from src.verify import match_quote

SITE = ROOT / "site"
OUT = ROOT / "outputs"
TYPES = ("yesno", "factoid", "list", "summary")
MAX_Q, MAX_SNIPS, MAX_SNIP, MAX_TOTAL = 600, 30, 4000, 20000
VERDICT_TMPL = (ROOT / "prompts" / "verdict_v1.txt").read_text()

_busy = threading.Lock()
_cache_lock = threading.Lock()


def config() -> dict:
    cfg = load_config()
    url = os.environ.get("OLLAMA_URL") or cfg["models"]["ollama_url"]
    if not os.environ.get("OLLAMA_URL") and not _ollama_up(url):
        url = "http://localhost:11434"  # default Ollama port, for people who cloned the repo
    cfg["models"]["ollama_url"] = url
    cfg["generation"]["cooldown_s"] = 0
    return cfg


def _ollama_up(url: str) -> bool:
    try:
        return requests.get(f"{url}/api/tags", timeout=1.5).ok
    except requests.RequestException:
        return False


def health() -> dict:
    cfg = config()
    url = cfg["models"]["ollama_url"]
    models = []
    try:
        models = [m["name"] for m in requests.get(f"{url}/api/tags", timeout=2).json().get("models", [])]
    except (requests.RequestException, ValueError):
        pass
    try:
        claude_bin()
        claude = "ok"
    except FileNotFoundError:
        claude = "missing"
    gens = [g for g in cfg["models"]["generators"] if g in models] or cfg["models"]["generators"]
    j = cfg["judges"]
    return {"ollama": "ok" if models else "down", "ollama_url": url, "claude": claude, "generators": gens,
            "default_generator": "llama3.1:8b" if "llama3.1:8b" in gens else gens[0],
            "judges": [["filter", f"{j['filter']['model']} (FILTER judge, as in M1/M2)"],
                       ["eval", f"{j['eval']['model']} (EVAL judge, cheaper)"]]}


def judge_one(claim: str, snippets: list[str], model: str) -> dict:
    """verdict_v1 for one claim, cached in outputs/demo_judge.jsonl by (model, claim, snippets)."""
    key = f"{model}|{hash_text(claim)}|{hash_text(chr(10).join(snippets))}"
    path = OUT / "demo_judge.jsonl"
    with _cache_lock:
        hit = load_cache(path).get(key)
    if hit:
        return {**hit, "cost_usd": 0.0, "cached": True}
    res = call(VERDICT_TMPL.format(snippets="\n".join(f"- {s}" for s in snippets), claim=claim), model=model)
    j = parse_json(res["text"])
    v = str(j.get("verdict", "")).strip().lower() or "not_supported"
    q = j.get("quote", "") if isinstance(j.get("quote", ""), str) else ""
    rec = {"key": key, "verdict": v, "quote": q, "match": match_quote(q, snippets)["score"] if q else 0,
           "cost_usd": res.get("cost_usd") or 0.0}
    with _cache_lock:
        OUT.mkdir(exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def validate(body: dict) -> dict:
    q = body.get("question")
    snips = body.get("snippets")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("question is required")
    if len(q) > MAX_Q:
        raise ValueError(f"question is longer than {MAX_Q} characters")
    if not isinstance(snips, list) or not snips or not all(isinstance(s, str) for s in snips):
        raise ValueError("at least one snippet is required")
    snips = [" ".join(s.split()) for s in snips if s.strip()][:MAX_SNIPS]
    if any(len(s) > MAX_SNIP for s in snips) or sum(map(len, snips)) > MAX_TOTAL:
        raise ValueError("snippets are too long")
    t = body.get("type") if body.get("type") in TYPES else "summary"
    cfg = load_config()
    g = body.get("generator") if body.get("generator") in cfg["models"]["generators"] else "llama3.1:8b"
    jk = body.get("judge") if body.get("judge") in ("filter", "eval") else "filter"
    ans = body.get("answer")
    ans = " ".join(ans.split()) if isinstance(ans, str) else ""
    if len(ans) > 4000:
        raise ValueError("answer is longer than 4000 characters")
    return {"question": " ".join(q.split()), "snippets": snips, "type": t, "generator": g,
            "judge_model": cfg["judges"][jk]["model"], "answer": ans}


def run_check(a: dict, emit) -> None:
    t0 = time.time()
    cfg = config()
    cost = 0.0
    emit({"event": "step", "step": "generate"})
    if a["answer"]:  # the user pasted an answer to check: no generation
        answer = a["answer"]
        emit({"event": "answer", "answer": answer, "exact": None, "model": "pasted by you", "latency_s": 0})
    else:
        prompt = build_prompt({"type": a["type"], "question": a["question"]}, a["snippets"], "v3")
        res = ollama(a["generator"], prompt, cfg, temperature=0.0, seed=cfg["seed"])
        ans, _ = parse_answer(res["text"], a["type"])
        answer = ans["ideal_answer"]
        emit({"event": "answer", "answer": answer, "exact": ans["exact_answer"], "model": a["generator"],
              "latency_s": round(res["latency_s"], 1)})

    emit({"event": "step", "step": "claims"})
    claims = split_claims(answer)
    emit({"event": "claims", "claims": claims})

    emit({"event": "step", "step": "judge"})
    verdicts: dict[int, dict] = {}
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(judge_one, c, a["snippets"], a["judge_model"]): i for i, c in enumerate(claims)}
        for fu in as_completed(futs):
            i = futs[fu]
            verdicts[i] = fu.result()
            cost += verdicts[i]["cost_usd"]
            emit({"event": "verdict", "i": i, "verdict": verdicts[i]["verdict"], "quote": verdicts[i]["quote"]})
    ok = {i: verdicts[i]["verdict"] == "supported" for i in verdicts}

    # M1: drop what the judge does not accept; fallback sentence if nothing is left
    kept = [c for i, c in enumerate(claims) if ok[i]]
    m1_body = join_claims(kept) if kept else FALLBACK
    m1 = {"answer": _with_decision(answer, m1_body), "kept": len(kept), "fallback": not kept}

    # M2k: rewrite each rejected claim from the evidence once, keep the rewrite only if the judge accepts it
    emit({"event": "step", "step": "rewrite"})
    rec = {"qid": "demo-" + hash_text(a["question"] + "\n".join(a["snippets"])), "snippets_used": a["snippets"]}
    parts, n_rew, n_ok = [], 0, 0
    with open(OUT / "rewrites_demo.jsonl", "a") as f:
        rcache = load_cache(OUT / "rewrites_demo.jsonl")
        for i, c in enumerate(claims):
            if ok[i]:
                parts.append({"text": c if c.rstrip().endswith((".", "!", "?")) else c + ".", "rewritten": False})
                continue
            n_rew += 1
            s = rewrite(c, rec, a["question"], a["generator"], cfg, rcache, f)
            emit({"event": "rewrite", "i": i, "sentence": s if len(s.split()) >= 3 else ""})
            if len(s.split()) >= 3:
                v = judge_one(s, a["snippets"], a["judge_model"])
                cost += v["cost_usd"]
                emit({"event": "rewrite", "i": i, "verdict": v["verdict"]})
                if v["verdict"] == "supported":
                    n_ok += 1
                    parts.append({"text": join_claims([s]), "rewritten": True})
    if parts:
        body = join_claims([p["text"] for p in parts])
        m2k = {"answer": _with_decision(answer, body), "flag_unverified": False}
        dec = _with_decision(answer, "x")
        if dec != "x":  # yes/no prefix kept as plain text
            parts.insert(0, {"text": dec[:-2], "rewritten": False})
    else:
        m2k = {"answer": answer, "flag_unverified": bool(claims)}
        parts = [{"text": answer, "rewritten": False}]
    m2k.update(parts=parts, kept_original=len(kept), rewritten=n_rew, rewrite_kept=n_ok)
    emit({"event": "done", "n_claims": len(claims), "m1": m1, "m2k": m2k, "judge_model": a["judge_model"],
          "cost_usd": round(cost, 5), "seconds": round(time.time() - t0, 1)})


class Handler(SimpleHTTPRequestHandler):
    server_version = "bioasq-verify"
    sys_version = ""

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the terminal quiet except for API calls
        if "/api/" in str(args[0] if args else ""):
            super().log_message(fmt, *args)

    def _local(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")  # blocks DNS-rebinding pages

    def _json(self, code: int, obj: dict):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "local access only"})
        if self.path.startswith("/api/health"):
            return self._json(200, health())
        if self.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        return super().do_GET()

    def do_POST(self):
        if not self._local() or self.path != "/api/check":
            return self._json(403 if not self._local() else 404, {"error": "not allowed"})
        origin = self.headers.get("Origin")
        if origin and origin.split("//")[-1].split(":")[0] not in ("127.0.0.1", "localhost"):
            return self._json(403, {"error": "cross-origin request refused"})
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json(415, {"error": "send JSON"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 100_000:
            return self._json(413, {"error": "request too large"})
        try:
            a = validate(json.loads(self.rfile.read(n)))
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        if not _busy.acquire(blocking=False):
            return self._json(429, {"error": "a check is already running; wait for it to finish"})
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.close_connection = True

            def emit(ev):
                self.wfile.write((json.dumps(ev) + "\n").encode())
                self.wfile.flush()

            try:
                run_check(a, emit)
            except BrokenPipeError:
                pass
            except Exception as e:  # report to the page, keep the server up
                msg = str(e)
                if isinstance(e, requests.RequestException):
                    msg = "Ollama is not reachable. Start it (ollama serve) and pull the model, e.g. ollama pull llama3.1:8b."
                try:
                    emit({"event": "error", "message": msg[:400]})
                except BrokenPipeError:
                    pass
        finally:
            _busy.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    if not (SITE / "data.json").exists():
        raise SystemExit("site/data.json missing: run python scripts/build_site.py")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, directory=str(SITE)))
    h = health()
    print(f"bioasq-verify live check: http://127.0.0.1:{a.port}/#/check")
    print(f"  Ollama {h['ollama']} at {h['ollama_url']} · Claude CLI {h['claude']}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
