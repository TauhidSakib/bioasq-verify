"""Excel version of the labelling task.

  export:  .venv/bin/python annotation/sheet.py export ~/Downloads/BioASQ_Claim_Labels.xlsx
  import:  .venv/bin/python annotation/sheet.py import ~/Downloads/BioASQ_Claim_Labels.xlsx
Import writes the labels into annotation/claims_to_label.csv (matched by claim_id).
"""
import csv
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

CSV = Path(__file__).with_name("claims_to_label.csv")
LABELS = ["supported", "not_supported", "unclear"]

GUIDE = [
    "HOW TO LABEL (about 1-1.5 hours, 200 claims)",
    "",
    "Go to the 'Labels' sheet. Each row has a QUESTION, a CLAIM (one sentence) and the EVIDENCE snippets.",
    "In column E (LABEL) pick from the drop-down:",
    "   supported      = the evidence states the claim, or clearly implies it",
    "   not_supported  = the evidence does not say it, contradicts it, or the claim adds something extra",
    "                    (a number, a name, or 'does' where the evidence only says 'may')",
    "   unclear        = the claim is too vague to check, or the evidence is ambiguous",
    "",
    "MAIN RULE: judge ONLY from the evidence in the row, not from what you know.",
    "A claim that is true in real life but is not in the evidence = not_supported.",
    "",
    "Column F (NOTE) is optional. Do not change, sort or delete any other column or row.",
    "Save the file (keep it as .xlsx, same name, in Downloads) and tell Claude 'labels done'.",
]


def export(path: str) -> None:
    rows = list(csv.DictReader(open(CSV)))
    wb = Workbook()
    g = wb.active
    g.title = "Instructions"
    for i, line in enumerate(GUIDE, 1):
        g.cell(i, 1, line).font = Font(bold=(i == 1), size=14 if i == 1 else 12)
    g.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Labels")
    head = ["#", "QUESTION", "CLAIM", "EVIDENCE SNIPPETS", "LABEL", "NOTE", "claim_id (do not edit)"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2F5597")
    for r in rows:
        ws.append([int(r["item"]), r["question"], r["claim"], r["snippets"], r["label"] or None, r["note"] or None,
                   r["claim_id"]])
    widths = {"A": 5, "B": 35, "C": 45, "D": 110, "E": 16, "F": 25, "G": 12}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = wrap
        row[2].font = Font(bold=True)
        row[4].fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Pick from the list",
                        error="Choose supported, not_supported or unclear.")
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(rows) + 1}")
    ws.freeze_panes = "B2"
    wb.active = 1
    wb.save(path)
    print(f"wrote {len(rows)} rows to {path}")


def import_(path: str) -> None:
    ws = load_workbook(path, read_only=True)["Labels"]
    got = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r and r[6]:
            lab = (str(r[4]).strip().lower().replace(" ", "_").replace("-", "_") if r[4] else "")
            lab = {"s": "supported", "n": "not_supported", "u": "unclear", "notsupported": "not_supported"}.get(lab, lab)
            got[r[6]] = (lab, r[5] or "")
    rows = list(csv.DictReader(open(CSV)))
    bad = [(row["item"], got[row["claim_id"]][0]) for row in rows
           if row["claim_id"] in got and got[row["claim_id"]][0] not in LABELS + [""]]
    for row in rows:
        if row["claim_id"] in got and got[row["claim_id"]][0] in LABELS:
            row["label"], row["note"] = got[row["claim_id"]][0], got[row["claim_id"]][1]
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    n = sum(bool(r["label"]) for r in rows)
    print(f"imported: {n}/{len(rows)} labelled; unreadable labels: {bad}")


if __name__ == "__main__":
    {"export": export, "import": import_}[sys.argv[1]](sys.argv[2])
