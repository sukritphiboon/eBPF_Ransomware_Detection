"""Aggregate per-family LOFO JSONs into thesis tables.

Reads every `<Family>.json` under --in-dir, writes:
    aggregate.csv  - spreadsheet-friendly
    aggregate.md   - thesis markdown table
    aggregate.tex  - LaTeX booktabs table

Example:
    python ML_Pipeline/evaluation/lofo_aggregate.py \
        --in-dir ML_Pipeline/logs/lofo_v478 \
        --out-dir ML_Pipeline/logs/lofo_v478
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLUMNS = [
    "Family", "MDR (%)", "AUC", "Recall", "Precision", "F1",
    "MBD3 (KB)", "TP", "FN", "FP", "TN",
]


def _row_from_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as e:
        print(f"  [WARN] skip {path.name}: {e}")
        return None
    m = data.get("metrics", {})
    mbd3 = m.get("MBD3_KB")
    mbd3_str = "inf" if mbd3 is None else f"{mbd3:.1f}"
    return {
        "Family":      data.get("family", path.stem),
        "MDR (%)":     f"{m.get('MDR', 0):.2f}",
        "AUC":         f"{m.get('AUC', 0):.4f}",
        "Recall":      f"{m.get('Recall', 0):.4f}",
        "Precision":   f"{m.get('Precision', 0):.4f}",
        "F1":          f"{m.get('F1', 0):.4f}",
        "MBD3 (KB)":   mbd3_str,
        "TP":          str(m.get("TP", 0)),
        "FN":          str(m.get("FN", 0)),
        "FP":          str(m.get("FP", 0)),
        "TN":          str(m.get("TN", 0)),
    }


def _to_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(COLUMNS) + "\n")
        for r in rows:
            fh.write(",".join(r[c] for c in COLUMNS) + "\n")


def _to_md(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(COLUMNS) + " |\n")
        fh.write("|" + "|".join(["---"] * len(COLUMNS)) + "|\n")
        for r in rows:
            fh.write("| " + " | ".join(r[c] for c in COLUMNS) + " |\n")


def _to_tex(rows: list[dict], path: Path) -> None:
    col_spec = "l" + "r" * (len(COLUMNS) - 1)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{LOFO Per-Family Results (v478)}",
        r"\label{tab:lofo-v478}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        " & ".join(COLUMNS).replace("%", r"\%") + r" \\",
        r"\midrule",
    ]
    for r in rows:
        cells = [r[c].replace("%", r"\%") for c in COLUMNS]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(in_dir.glob("*.json")):
        if path.name.startswith("aggregate"):
            continue
        row = _row_from_json(path)
        if row is not None:
            rows.append(row)

    if not rows:
        print(f"[WARN] no fold JSONs in {in_dir}")
        return

    _to_csv(rows, out_dir / "aggregate.csv")
    _to_md(rows,  out_dir / "aggregate.md")
    _to_tex(rows, out_dir / "aggregate.tex")
    print(f"[OK] aggregated {len(rows)} folds -> {out_dir}")


if __name__ == "__main__":
    main()
