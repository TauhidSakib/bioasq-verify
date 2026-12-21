"""Terminal labelling tool for annotation/claims_to_label.csv.

Run:  .venv/bin/python annotation/label.py
Keys: s = supported, n = not supported, u = unclear, b = back one, q = save and quit.
Progress is saved after every label; re-running resumes at the first unlabelled claim.

Guideline: label "supported" only if the snippets shown state the claim (or something
that clearly entails it). Background knowledge you happen to know does not count.
Use "unclear" when the claim is too vague to check or the snippets are ambiguous.
"""
import csv
import re
import sys
from pathlib import Path

F = Path(__file__).with_name("claims_to_label.csv")
KEYS = {"s": "supported", "n": "not_supported", "u": "unclear"}
STOP = set("the a an of in on and or to is are was were for with by that this as be it its from at".split())
BOLD, END, DIM = "\033[1;33m", "\033[0m", "\033[2m"


def highlight(text, claim):
    words = {w for w in re.findall(r"[a-z0-9]+", claim.lower()) if w not in STOP and len(w) > 2}
    return re.sub(r"[A-Za-z0-9]+", lambda m: BOLD + m.group(0) + END if m.group(0).lower() in words else m.group(0), text)


def main():
    rows = list(csv.DictReader(open(F)))
    i = next((k for k, r in enumerate(rows) if not r["label"]), len(rows))
    while i < len(rows):
        r = rows[i]
        print("\033[2J\033[H", end="")
        done = sum(bool(x["label"]) for x in rows)
        print(f"{DIM}[{done}/{len(rows)} labelled]  item {r['item']}{END}\n")
        print(f"QUESTION: {r['question']}\n")
        print(f"CLAIM:    {BOLD}{r['claim']}{END}\n")
        print("SNIPPETS (claim words highlighted):")
        print(highlight(r["snippets"], r["claim"]))
        k = input("\n[s]upported / [n]ot supported / [u]nclear / [b]ack / [q]uit > ").strip().lower()
        if k == "q":
            break
        if k == "b":
            i = max(0, i - 1)
            continue
        if k in KEYS:
            r["label"] = KEYS[k]
            with open(F, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            i += 1
    print(f"saved: {sum(bool(x['label']) for x in rows)}/{len(rows)} labelled")


if __name__ == "__main__":
    sys.exit(main())
