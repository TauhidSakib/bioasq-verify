"""Claude as a support judge, called through the local Claude Code CLI in headless mode
(`claude -p`, the author's subscription; no API key). Every call is cached to
outputs/<cache>.jsonl with its token usage and the CLI's reported list-price cost
(`total_cost_usd`), so cost per run can be reported.

Settings: model claude-opus-5-5, effort low, no tools, no MCP, no settings files,
short system prompt replacing the Claude Code default, run from an empty directory.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data_load import ROOT
from .generate import load_cache
from .verify import match_quote

MODEL = "claude-opus-5-5"
SYSTEM = "You are a careful biomedical fact checker. Answer with a JSON object only."
_lock = threading.Lock()


def claude_bin() -> str:
    found = shutil.which("claude")
    if found:
        return found
    exts = sorted(Path.home().glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    if not exts:
        raise FileNotFoundError("claude CLI not found")
    return str(exts[-1])


def call(prompt: str, model: str = MODEL, effort: str = "low", retries: int = 4) -> dict:
    cmd = [claude_bin(), "-p", "--model", model, "--output-format", "json", "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--no-session-persistence", "--effort", effort, "--system-prompt", SYSTEM]
    cwd = tempfile.mkdtemp(prefix="cj_")
    for attempt in range(retries):
        t = time.time()
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=600)
        try:
            j = json.loads(p.stdout)
            if j.get("is_error"):
                raise ValueError(j.get("result", "error"))
            u = j.get("usage", {})
            return {"text": j.get("result", ""), "latency_s": round(time.time() - t, 2),
                    "cost_usd": j.get("total_cost_usd"), "input_tokens": u.get("input_tokens"),
                    "cache_read_tokens": u.get("cache_read_input_tokens"),
                    "cache_write_tokens": u.get("cache_creation_input_tokens"),
                    "output_tokens": u.get("output_tokens"), "stop_reason": j.get("stop_reason")}
        except (ValueError, json.JSONDecodeError):
            if attempt == retries - 1:
                raise RuntimeError(f"claude call failed: {p.stdout[:300]} {p.stderr[:300]}")
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("unreachable")


def parse_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    try:
        return json.loads(s[s.find("{"): s.rfind("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {}


def judge_verdicts(items: list[dict], cache_name: str, prompt_version: str = "v1", workers: int = 3,
                   log_every: int = 50) -> dict[str, dict]:
    """items: claim_id, claim, snippets. Returns claim_id -> record (verdict, quote, match, cost)."""
    path = ROOT / "outputs" / f"{cache_name}.jsonl"
    cache = load_cache(path)
    tmpl = (ROOT / "prompts" / f"verdict_{prompt_version}.txt").read_text()
    todo = [it for it in items if it["claim_id"] not in cache]
    done = [0]

    def work(it):
        prompt = tmpl.format(snippets="\n".join(f"- {s}" for s in it["snippets"]), claim=it["claim"])
        res = call(prompt)
        j = parse_json(res["text"])
        v = str(j.get("verdict", "")).strip().lower()
        q = j.get("quote", "") if isinstance(j.get("quote", ""), str) else ""
        rec = {"key": it["claim_id"], "claim_id": it["claim_id"], "verdict": v, "quote": q,
               "match": match_quote(q, it["snippets"]), "model": MODEL, "prompt_version": prompt_version,
               **{k: res[k] for k in ("latency_s", "cost_usd", "input_tokens", "cache_read_tokens",
                                      "cache_write_tokens", "output_tokens", "stop_reason")}}
        with _lock:
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            cache[it["claim_id"]] = rec
            done[0] += 1
            if done[0] % log_every == 0:
                print(f"[{cache_name}] {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    return {it["claim_id"]: cache[it["claim_id"]] for it in items}


def supported(rec: dict, need_quote: bool = True) -> bool:
    return rec["verdict"] == "supported" and (rec["match"]["found"] or not need_quote)
