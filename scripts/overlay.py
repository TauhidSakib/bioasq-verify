"""Always-on-top progress overlay for the bioasq-verify pipeline.

Run:  ~/bioasq-verify/.venv/bin/python ~/bioasq-verify/scripts/overlay.py [path/to/run_all.log]
Drag to move. Double-click to shrink/expand. Close with the x (does not stop the pipeline).
Reads only outputs/*.jsonl line counts, the pipeline log, and the label CSV.
"""
import csv
import re
import subprocess
import sys
import time
import tkinter as tk
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "run_all.log"

# (label, output file, target count or None for judges, seconds per item estimate)
GEN = [
    ("B1 Qwen (test)", "test_b1_qwen2_v3", 619, 5),
    ("B1 Llama (test)", "test_b1_llama3_v3", 619, 5),
    ("B1 Mistral (test)", "test_b1_mistral_v3", 619, 5),
    ("B2 Ensemble", "test_b2_ensemble_v3", 619, 0.01),
    ("Filter judge (test)", "judge_filter_test", None, 3),
    ("Eval judge (test)", "judge_eval_test", None, 3.5),
    ("B3 k=1", "test_b3_llama3_k1", 200, 3),
    ("B3 k=3", "test_b3_llama3_k3", 200, 3),
    ("B3 k=5", "test_b3_llama3_k5", 200, 3.5),
    ("B3 k=10", "test_b3_llama3_k10", 200, 4),
    ("M3 samples s1", "test_m3_llama3_s1", 311, 5),
    ("M3 samples s2", "test_m3_llama3_s2", 311, 5),
    ("M3 samples s3", "test_m3_llama3_s3", 311, 5),
    ("M3 samples s4", "test_m3_llama3_s4", 311, 5),
    ("PubMedQA answers", "pqa_b1_llama3_v3", 500, 3),
    ("PubMedQA filter judge", "judge_filter_pqa", None, 2.5),
    ("PubMedQA eval judge", "judge_eval_pqa", None, 3),
]
# Rough claim counts until the log states the real number.
JUDGE_GUESS = {"judge_filter_test": 2500, "judge_eval_test": 6600, "judge_filter_pqa": 1200, "judge_eval_pqa": 1200}

BG, FG, DIM, ACC, OK, BAD, BAR = "#15171c", "#e8e8e8", "#8a8f98", "#4f9dff", "#3ccf7a", "#ff6b6b", "#2a2e36"


def count(name):
    p = ROOT / "outputs" / f"{name}.jsonl"
    if not p.exists():
        return 0, None
    with open(p, "rb") as f:
        n = sum(1 for _ in f)
    return n, p.stat().st_mtime


def judge_targets(log_text):
    t = {}
    for role, n, runs in re.findall(r"== (\w+) judge \([^)]*\) on (\d+) unique claims from (\[.*?\])", log_text):
        suffix = "pqa" if "pqa_" in runs else "test"
        key = f"judge_{role}_{suffix}"
        t[key] = t.get(key, 0) + int(n)  # B3 claims are added to the same eval cache
    return t


def labels():
    p = ROOT / "annotation" / "claims_to_label.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    return sum(bool(r["label"]) for r in rows), len(rows)


def ollama_model():
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=3).stdout.splitlines()[1:]
        return out[0].split()[0] if out else "none"
    except Exception:
        return "?"


class Overlay:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("bioasq-verify")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.93)
        self.root.configure(bg=BG)
        w = 330
        self.root.geometry(f"{w}x10+{self.root.winfo_screenwidth() - w - 20}+40")
        self.small = False
        self.hist = deque(maxlen=200)  # (time, weighted work done)
        self.c = tk.Canvas(self.root, width=w, height=10, bg=BG, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.c.bind("<ButtonPress-1>", self._start)
        self.c.bind("<B1-Motion>", self._drag)
        self.c.bind("<Double-Button-1>", lambda e: self._toggle())
        self.w = w
        self.tick()

    def _start(self, e):
        self._x, self._y = e.x, e.y
        if e.x > self.w - 22 and e.y < 22:
            self.root.destroy()

    def _drag(self, e):
        self.root.geometry(f"+{self.root.winfo_x() + e.x - self._x}+{self.root.winfo_y() + e.y - self._y}")

    def _toggle(self):
        self.small = not self.small

    def bar(self, y, frac, color, h=6):
        x0, x1 = 14, self.w - 14
        self.c.create_rectangle(x0, y, x1, y + h, fill=BAR, outline="")
        if frac > 0:
            self.c.create_rectangle(x0, y, x0 + (x1 - x0) * min(frac, 1), y + h, fill=color, outline="")

    def tick(self):
        log = LOG.read_text(errors="ignore") if LOG.exists() else ""
        jt = judge_targets(log)
        now = time.time()
        rows, done_w, total_w = [], 0.0, 0.0
        for label, name, target, sec in GEN:
            n, mtime = count(name)
            tgt = target or jt.get(name) or JUDGE_GUESS[name]
            est = target is None and name not in jt
            # the eval judge on test runs twice (B1 claims, then B3 claims)
            need = 2 if name == "judge_eval_test" else 1
            finished = (log.count(f"JUDGE_DONE {name.split('_')[1]} {name.split('_')[2]}") >= need
                        if target is None else n >= tgt)
            if finished:
                n = tgt = max(n, 1) if target is None else tgt
            running = mtime is not None and now - mtime < 90 and not finished
            rows.append((label, n, tgt, est, finished, running))
            done_w += min(n, tgt) * sec
            total_w += tgt * sec
        self.hist.append((now, done_w))
        rate = None
        old = [h for h in self.hist if now - h[0] > 120]
        if old:
            t0, w0 = old[-1]
            rate = (done_w - w0) / (now - t0) if now > t0 else None
        frac = done_w / total_w if total_w else 0
        failed = log.count("FAILED:")
        retries = log.count("RETRY")
        alldone = "RUN_ALL_DONE" in log

        c = self.c
        c.delete("all")
        y = 12
        c.create_text(14, y, text="bioasq-verify", fill=FG, anchor="nw", font=("Helvetica", 13, "bold"))
        c.create_text(self.w - 14, y, text="x", fill=DIM, anchor="ne", font=("Helvetica", 12))
        y += 24
        status = "ALL DONE" if alldone else ("FAILED stage!" if failed else "running")
        col = OK if alldone else (BAD if failed else ACC)
        c.create_text(14, y, text=f"{frac * 100:5.1f}%  ·  {status}", fill=col, anchor="nw", font=("Helvetica", 12, "bold"))
        if rate and rate > 0 and not alldone:
            secs = (total_w - done_w) / rate
            eta = time.strftime("%a %H:%M", time.localtime(now + secs))
            c.create_text(self.w - 14, y, text=f"~{secs / 3600:.1f} h left · {eta}", fill=DIM, anchor="ne",
                          font=("Helvetica", 11))
        else:
            c.create_text(self.w - 14, y, text="ETA: measuring…", fill=DIM, anchor="ne", font=("Helvetica", 11))
        y += 20
        self.bar(y, frac, col, 9)
        y += 18
        if not self.small:
            for label, n, tgt, est, finished, running in rows:
                mark, mcol = ("✓", OK) if finished else (("●", ACC) if running else ("·", DIM))
                c.create_text(14, y, text=mark, fill=mcol, anchor="nw", font=("Helvetica", 11))
                c.create_text(30, y, text=label, fill=FG if (running or finished) else DIM, anchor="nw",
                              font=("Helvetica", 11))
                right = "done" if finished else f"{n}/{'~' if est else ''}{tgt}"
                c.create_text(self.w - 14, y, text=right, fill=DIM, anchor="ne", font=("Menlo", 10))
                y += 15
                if running:
                    self.bar(y, n / tgt if tgt else 0, ACC, 3)
                    y += 6
            y += 6
        lab = labels()
        if lab:
            d, t = lab
            lc = OK if d == t else BAD
            c.create_text(14, y, text=f"Your labels: {d}/{t}" + ("" if d == t else "  ← needed for M1/M2"),
                          fill=lc, anchor="nw", font=("Helvetica", 11, "bold"))
            y += 16
            self.bar(y, d / t, lc, 4)
            y += 12
        c.create_text(14, y, text=f"model: {ollama_model()}   retries: {retries}   failed: {failed}", fill=DIM,
                      anchor="nw", font=("Menlo", 9))
        y += 14
        c.create_text(14, y, text=f"updated {time.strftime('%H:%M:%S')} · double-click to fold", fill=DIM,
                      anchor="nw", font=("Menlo", 9))
        y += 18
        c.configure(height=y)
        self.root.geometry(f"{self.w}x{y}")
        self.root.after(5000, self.tick)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    Overlay().run()
