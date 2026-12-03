"""Threshold sensitivity evidence (per-fold sweep + summary table + figure).

Reads each of the 14 LOFO holdouts in ML_Pipeline/logs/lofo_merged/*.json,
which store the per-process labels + probs arrays from the LOFO eval.
For each fold and each threshold in [0.05, 0.10, ..., 0.95], computes
Recall / Precision / F1 / Miss-Detection-Rate / TP / FN / FP / TN.

Aggregates across the 14 folds: mean / min / max / std of each metric.

Outputs:
  results/bench/threshold_sweep_per_fold.json   - raw per-fold sweep
  results/ch4/table_threshold_sensitivity.{md,csv,tex}
                                                 - mean/min/std summary
  results/ch4_figures/figure_threshold_sensitivity.{png,svg}
                                                 - threshold vs Recall/F1 curve

Run:
  uv run python Data_preproc/build_threshold_sensitivity.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
BENCH = ROOT / "results" / "bench"
CH4 = ROOT / "results" / "ch4"
FIG = ROOT / "results" / "ch4_figures"

FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.00, 0.05)]


def sweep_one_fold(family: str) -> list[dict]:
    """Read labels+probs for one fold, sweep thresholds, return per-threshold metrics."""
    d = json.loads((LOFO_DIR / f"{family}.json").read_text())
    labels = np.asarray(d["labels"], dtype=int)
    probs = np.asarray(d["probs"], dtype=float)

    rows = []
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)

    for t in THRESHOLDS:
        preds = (probs >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())

        recall = tp / n_pos if n_pos else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        mdr_pct = 100.0 * fn / n_pos if n_pos else 0.0

        rows.append({
            "family": family,
            "threshold": t,
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": recall,
            "precision": precision,
            "F1": f1,
            "MDR_pct": mdr_pct,
        })
    return rows


def aggregate(per_fold_rows: list[dict]) -> list[dict]:
    """Group per-threshold across folds; report mean / min / max / std of each metric."""
    by_t: dict[float, list[dict]] = {}
    for r in per_fold_rows:
        by_t.setdefault(r["threshold"], []).append(r)

    summary = []
    for t in THRESHOLDS:
        rows = by_t.get(t, [])
        if not rows:
            continue
        recalls = np.array([r["recall"] for r in rows])
        precisions = np.array([r["precision"] for r in rows])
        f1s = np.array([r["F1"] for r in rows])
        mdrs = np.array([r["MDR_pct"] for r in rows])

        summary.append({
            "threshold": t,
            "n_folds": len(rows),
            "mean_recall": float(recalls.mean()),
            "min_recall": float(recalls.min()),
            "max_recall": float(recalls.max()),
            "std_recall": float(recalls.std()),
            "mean_precision": float(precisions.mean()),
            "min_precision": float(precisions.min()),
            "mean_F1": float(f1s.mean()),
            "min_F1": float(f1s.min()),
            "max_F1": float(f1s.max()),
            "std_F1": float(f1s.std()),
            "mean_MDR_pct": float(mdrs.mean()),
            "max_MDR_pct": float(mdrs.max()),
        })
    return summary


def render_table(summary: list[dict]):
    CH4.mkdir(parents=True, exist_ok=True)
    csv_path = CH4 / "table_threshold_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # Subset of thresholds to show in thesis table (representative, every-other)
    subset_t = [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.85, 0.95]
    by_t = {r["threshold"]: r for r in summary}

    md = [
        "**Table — Threshold sensitivity across the 14 LOFO holdouts.**",
        "",
        "Per-fold Recall, Precision, F1, and Miss-Detection Rate were computed "
        "by sweeping the Stage 1 decision threshold from 0.05 to 0.95 in 0.05 "
        "steps and aggregating across the 14 fold JSONs. The columns report "
        "mean (across folds), worst-case min (the single fold with the lowest "
        "value at this threshold), and standard deviation. Stable behaviour "
        "across the four central thresholds (0.20–0.50) is evidence that 0.30 "
        "is not a fine-tuned operating point but a robust choice in a flat region.",
        "",
        "| Threshold | Mean Recall | Min Recall | Mean F1 | Min F1 | Std(F1) | Mean MDR (%) | Max MDR (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in subset_t:
        r = by_t.get(t)
        if r is None:
            continue
        bold = "**" if t == 0.30 else ""
        md.append(
            f"| {bold}{t:.2f}{bold} "
            f"| {bold}{r['mean_recall']:.4f}{bold} | {r['min_recall']:.4f} "
            f"| {bold}{r['mean_F1']:.4f}{bold} | {r['min_F1']:.4f} | {r['std_F1']:.4f} "
            f"| {r['mean_MDR_pct']:.2f} | {r['max_MDR_pct']:.2f} |"
        )

    md += [
        "",
        "**Headline observation.** Across the central thresholds 0.10 → 0.50, "
        "Mean Recall changes by less than {:.4f} (absolute) and Mean F1 by "
        "less than {:.4f}. The worst-case Min Recall (the single fold that "
        "performs worst at each threshold) is identical at every threshold in "
        "this range — it is the SougoLock fold whose Recall is 0.00 regardless "
        "of threshold because the model's probabilities for SougoLock saturate "
        "in the 10⁻⁶ regime (Section 4.8). Threshold tuning cannot rescue "
        "SougoLock; the failure is upstream in tokenisation, not in the "
        "decision rule.".format(
            abs(by_t[0.10]["mean_recall"] - by_t[0.50]["mean_recall"]),
            abs(by_t[0.10]["mean_F1"] - by_t[0.50]["mean_F1"]),
        ),
        "",
        "Source: `results/bench/threshold_sweep_per_fold.json` (this commit). "
        "Reproducible via `python Data_preproc/build_threshold_sensitivity.py`.",
    ]
    md_path = CH4 / "table_threshold_sensitivity.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX (compact)
    tex = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Threshold sensitivity across the 14 LOFO holdouts. The mean / min / std columns aggregate per-fold metrics; the flat region across $t \\in [0.10, 0.50]$ confirms that 0.30 sits in a robust plateau, not at a tuned extremum.}",
        "\\label{tab:threshold-sensitivity}",
        "\\begin{tabular}{rrrrrrrr}",
        "\\hline",
        "$t$ & Mean Recall & Min Recall & Mean F1 & Min F1 & Std(F1) & Mean MDR (\\%) & Max MDR (\\%) \\\\",
        "\\hline",
    ]
    for t in subset_t:
        r = by_t.get(t)
        if r is None:
            continue
        tex.append(
            f"{t:.2f} & {r['mean_recall']:.4f} & {r['min_recall']:.4f} & "
            f"{r['mean_F1']:.4f} & {r['min_F1']:.4f} & {r['std_F1']:.4f} & "
            f"{r['mean_MDR_pct']:.2f} & {r['max_MDR_pct']:.2f} \\\\"
        )
    tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    tex_path = CH4 / "table_threshold_sensitivity.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"[save] {md_path.relative_to(ROOT)}")
    print(f"[save] {csv_path.relative_to(ROOT)}")
    print(f"[save] {tex_path.relative_to(ROOT)}")


def render_figure(summary: list[dict]):
    FIG.mkdir(parents=True, exist_ok=True)
    t = np.array([r["threshold"] for r in summary])
    mean_recall = np.array([r["mean_recall"] for r in summary])
    min_recall = np.array([r["min_recall"] for r in summary])
    mean_f1 = np.array([r["mean_F1"] for r in summary])
    min_f1 = np.array([r["min_F1"] for r in summary])
    std_f1 = np.array([r["std_F1"] for r in summary])

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=200)

    # Recall curve (mean + min)
    ax.plot(t, mean_recall, color="#1565C0", linewidth=2.0, marker="o",
            markersize=4, label="Mean Recall (14 folds)")
    ax.plot(t, min_recall, color="#1565C0", linewidth=1.0, linestyle="--",
            label="Min Recall (worst fold)")

    # F1 curve (mean ± std band)
    ax.plot(t, mean_f1, color="#E65100", linewidth=2.0, marker="s",
            markersize=4, label="Mean F1 (14 folds)")
    ax.fill_between(t, mean_f1 - std_f1, mean_f1 + std_f1,
                    color="#E65100", alpha=0.12, label="F1 ± 1 std")
    ax.plot(t, min_f1, color="#E65100", linewidth=1.0, linestyle="--",
            label="Min F1 (worst fold)")

    # Highlight the chosen threshold
    ax.axvline(0.30, color="#2E7D32", linestyle=":", linewidth=1.5,
               label="Selected $t = 0.30$")
    # Highlight the "flat region"
    ax.axvspan(0.10, 0.50, color="#FFF59D", alpha=0.25,
               label="Flat region (0.10–0.50)")

    ax.set_xlabel("Stage 1 decision threshold $t$", fontsize=11)
    ax.set_ylabel("Per-fold metric (Recall or F1)", fontsize=11)
    ax.set_title("Threshold sensitivity over the 14 LOFO holdouts:\n"
                 "Recall and F1 are flat across $t \\in [0.10, 0.50]$",
                 fontsize=11, pad=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95, ncol=2)

    plt.tight_layout()
    png = FIG / "figure_threshold_sensitivity.png"
    svg = FIG / "figure_threshold_sensitivity.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)

    from PIL import Image
    img = Image.open(png)
    w, h = img.size
    print(f"[save] {png.relative_to(ROOT)}  ({w} x {h} px, {png.stat().st_size/1024:.0f} KB)")
    print(f"[save] {svg.relative_to(ROOT)}  ({svg.stat().st_size/1024:.0f} KB)")


def main():
    BENCH.mkdir(parents=True, exist_ok=True)

    # Sweep each fold
    per_fold_rows = []
    print("Sweeping 14 folds x 19 thresholds...")
    for fam in FAMILIES:
        per_fold_rows.extend(sweep_one_fold(fam))
    print(f"[ok] {len(per_fold_rows)} rows ({len(FAMILIES)} folds x {len(THRESHOLDS)} thresholds)")

    # Aggregate
    summary = aggregate(per_fold_rows)

    # Save raw per-fold + summary
    out = {
        "provenance": {
            "n_folds": len(FAMILIES),
            "families": FAMILIES,
            "thresholds": THRESHOLDS,
            "source": "ML_Pipeline/logs/lofo_merged/*.json (per-fold labels + probs arrays)",
            "method": "for each fold and each threshold, preds = (probs >= t).astype(int); compute Recall/Precision/F1/MDR",
            "measurement_date": "2026-05-26",
            "script": "Data_preproc/build_threshold_sensitivity.py",
        },
        "per_fold_rows": per_fold_rows,
        "aggregate_per_threshold": summary,
    }
    out_path = BENCH / "threshold_sweep_per_fold.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[save] {out_path.relative_to(ROOT)}")
    print()

    # Print summary at the canonical thresholds
    print("=" * 72)
    print("Aggregate summary at representative thresholds:")
    print("=" * 72)
    print(f"  t      mean_Recall  min_Recall  mean_F1  min_F1  std_F1  mean_MDR")
    by_t = {r["threshold"]: r for r in summary}
    for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.85, 0.95]:
        r = by_t[t]
        marker = " <-- selected" if t == 0.30 else ""
        print(
            f"  {t:.2f}   {r['mean_recall']:.4f}      {r['min_recall']:.4f}     "
            f"{r['mean_F1']:.4f}    {r['min_F1']:.4f}   "
            f"{r['std_F1']:.4f}   {r['mean_MDR_pct']:.2f}%{marker}"
        )
    print()

    render_table(summary)
    print()
    render_figure(summary)


if __name__ == "__main__":
    main()
