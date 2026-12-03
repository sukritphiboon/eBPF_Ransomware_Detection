"""Threshold provenance — produces figure + table justifying Stage 1 = 0.30, Stage 2 = 0.85.

Sources:
  results/bench/threshold_sweep_all_folds.json   per-family LOFO Stage 1 sweep (13 families)
  results/bench/threshold_sweep.json             final model on full test split (single curve)
  results/bench/f1_after_stage2.json             Stage 2 F1 effect (cons / opt) per family

Outputs:
  results/ch4/fig_threshold_provenance.png      4-panel figure
  results/ch4/fig_threshold_provenance.svg
  results/ch4/table_threshold_provenance.md     headline table at canonical thresholds
  results/ch4/table_threshold_provenance.csv

Run:
  python Data_preproc/threshold_provenance.py
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "results" / "bench"
OUT = ROOT / "results" / "ch4"
OUT.mkdir(exist_ok=True)

STAGE1_THRESHOLD = 0.30
STAGE2_THRESHOLD = 0.85
KEY_THRESHOLDS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.85, 0.95, 0.99]


def load_lofo_sweep() -> tuple[list[float], dict[str, dict[float, dict]]]:
    raw = json.loads((BENCH / "threshold_sweep_all_folds.json").read_text())
    families = list(raw.keys())
    thresholds = sorted({float(t) for t in raw[families[0]].keys()})
    out = {fam: {float(t): metrics for t, metrics in d.items()} for fam, d in raw.items()}
    return thresholds, out


def load_test_sweep() -> list[dict]:
    return json.loads((BENCH / "threshold_sweep.json").read_text())


def aggregate_lofo(sweep: dict[str, dict[float, dict]], thresholds: list[float], key: str) -> dict[float, dict]:
    agg: dict[float, dict] = {}
    for t in thresholds:
        vals = [sweep[fam][t][key] for fam in sweep]
        agg[t] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "std": float(np.std(vals)),
        }
    return agg


def make_figure(thresholds, lofo_sweep, test_sweep) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Threshold provenance — Stage 1 (0.30) and Stage 2 (0.85) work-points",
        fontsize=13, fontweight="bold",
    )

    fams = list(lofo_sweep.keys())
    cmap = plt.get_cmap("tab20")

    # Panel 1 — F1 per family (LOFO Stage 1)
    ax = axes[0, 0]
    for i, fam in enumerate(fams):
        f1s = [lofo_sweep[fam][t]["F1"] for t in thresholds]
        ax.plot(thresholds, f1s, color=cmap(i), alpha=0.45, linewidth=1, label=fam if i < 7 else None)
    f1_mean = [statistics.mean(lofo_sweep[fam][t]["F1"] for fam in fams) for t in thresholds]
    ax.plot(thresholds, f1_mean, color="black", linewidth=2.5, label="LOFO mean (n=13)")
    ax.axvline(STAGE1_THRESHOLD, color="tab:red", linestyle="--", alpha=0.7, label=f"Stage 1 = {STAGE1_THRESHOLD}")
    ax.axvline(STAGE2_THRESHOLD, color="tab:purple", linestyle="--", alpha=0.7, label=f"Stage 2 = {STAGE2_THRESHOLD}")
    ax.set_xlabel("Stage 1 threshold")
    ax.set_ylabel("F1 (Stage 1 only)")
    ax.set_title("(a) Per-fold F1 — flat across [0.05, 0.50]")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower left", ncol=2)

    # Panel 2 — MDR per family
    ax = axes[0, 1]
    for i, fam in enumerate(fams):
        mdrs = [lofo_sweep[fam][t]["MDR"] for t in thresholds]
        ax.plot(thresholds, mdrs, color=cmap(i), alpha=0.45, linewidth=1)
    mdr_mean = [statistics.mean(lofo_sweep[fam][t]["MDR"] for fam in fams) for t in thresholds]
    ax.plot(thresholds, mdr_mean, color="black", linewidth=2.5, label="LOFO mean")
    ax.axvline(STAGE1_THRESHOLD, color="tab:red", linestyle="--", alpha=0.7)
    ax.axvline(STAGE2_THRESHOLD, color="tab:purple", linestyle="--", alpha=0.7)
    ax.set_xlabel("Stage 1 threshold")
    ax.set_ylabel("MDR (%) — lower is better")
    ax.set_title("(b) Per-fold MDR — flat across all thresholds (model output is bimodal)")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3 — FP count per family (log scale)
    ax = axes[1, 0]
    for i, fam in enumerate(fams):
        fps = [max(1, lofo_sweep[fam][t]["FP"]) for t in thresholds]
        ax.plot(thresholds, fps, color=cmap(i), alpha=0.45, linewidth=1)
    fp_mean = [statistics.mean(lofo_sweep[fam][t]["FP"] for fam in fams) for t in thresholds]
    ax.plot(thresholds, fp_mean, color="black", linewidth=2.5, label="LOFO mean")
    ax.axvline(STAGE1_THRESHOLD, color="tab:red", linestyle="--", alpha=0.7)
    ax.axvline(STAGE2_THRESHOLD, color="tab:purple", linestyle="--", alpha=0.7)
    ax.set_xlabel("Stage 1 threshold")
    ax.set_ylabel("FP count (Stage 1 only)")
    ax.set_yscale("log")
    ax.set_title("(c) Per-fold FP — bimodal model output, knee at 0.70")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8)

    # Panel 4 — Final model on test split
    ax = axes[1, 1]
    ts = [r["threshold"] for r in test_sweep]
    fpr = [r["FP_rate_pct"] for r in test_sweep]
    rec = [r["Recall"] * 100 for r in test_sweep]
    ax.plot(ts, fpr, color="tab:red", linewidth=2.0, marker="o", markersize=4, label="FPR (%)")
    ax.plot(ts, rec, color="tab:green", linewidth=2.0, marker="s", markersize=4, label="Recall (%)")
    ax.axvline(STAGE1_THRESHOLD, color="tab:red", linestyle="--", alpha=0.4)
    ax.axvline(STAGE2_THRESHOLD, color="tab:purple", linestyle="--", alpha=0.4)
    ax.set_xlabel("Stage 1 threshold")
    ax.set_ylabel("Rate (%)")
    ax.set_title("(d) Final model on test split (n=71,073) — Recall stays at 100% to 0.95")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    png = OUT / "fig_threshold_provenance.png"
    svg = OUT / "fig_threshold_provenance.svg"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png


def make_table(thresholds, lofo_sweep, test_sweep) -> tuple[Path, Path]:
    fams = list(lofo_sweep.keys())
    rows: list[dict] = []
    for t in KEY_THRESHOLDS:
        if t not in thresholds:
            continue
        f1s = [lofo_sweep[fam][t]["F1"] for fam in fams]
        mdrs = [lofo_sweep[fam][t]["MDR"] for fam in fams]
        fps = [lofo_sweep[fam][t]["FP"] for fam in fams]
        recs = [lofo_sweep[fam][t]["R"] for fam in fams]
        # final model test row
        test_row = next((r for r in test_sweep if abs(r["threshold"] - t) < 1e-9), None)
        rows.append({
            "threshold": t,
            "lofo_mean_F1": round(statistics.mean(f1s), 4),
            "lofo_mean_Recall": round(statistics.mean(recs), 4),
            "lofo_mean_MDR_pct": round(statistics.mean(mdrs), 2),
            "lofo_mean_FP": round(statistics.mean(fps), 1),
            "lofo_total_FP": int(sum(fps)),
            "test_FP": (test_row["FP"] if test_row else None),
            "test_FPR_pct": (test_row["FP_rate_pct"] if test_row else None),
            "test_Recall": (test_row["Recall"] if test_row else None),
        })

    csv_path = OUT / "table_threshold_provenance.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "**Table — Stage 1 threshold sweep across LOFO folds and final-model test split.**",
        "",
        "Source: `results/bench/threshold_sweep_all_folds.json` (n=13 LOFO folds), `results/bench/threshold_sweep.json` (n=71,073 procs in test split). Stage 1 only — heuristic Stage 2 not applied. Bolded rows are the canonical Stage 1 (0.30) and Stage 2 input (0.85) work-points.",
        "",
        "| Threshold | LOFO mean F1 | LOFO mean Recall | LOFO mean MDR (%) | LOFO mean FP | LOFO total FP | Test FP | Test FPR (%) | Test Recall |",
        "|----------:|-------------:|-----------------:|------------------:|-------------:|--------------:|--------:|-------------:|------------:|",
    ]
    for r in rows:
        is_s1 = abs(r["threshold"] - STAGE1_THRESHOLD) < 1e-9
        is_s2 = abs(r["threshold"] - STAGE2_THRESHOLD) < 1e-9
        b = "**" if (is_s1 or is_s2) else ""
        test_fp = f"{r['test_FP']}" if r["test_FP"] is not None else "—"
        test_fpr = f"{r['test_FPR_pct']:.4f}" if r["test_FPR_pct"] is not None else "—"
        test_rec = f"{r['test_Recall']:.4f}" if r["test_Recall"] is not None else "—"
        md_lines.append(
            f"| {b}{r['threshold']:.2f}{b} "
            f"| {b}{r['lofo_mean_F1']:.4f}{b} "
            f"| {b}{r['lofo_mean_Recall']:.4f}{b} "
            f"| {b}{r['lofo_mean_MDR_pct']:.2f}{b} "
            f"| {b}{r['lofo_mean_FP']:.1f}{b} "
            f"| {b}{r['lofo_total_FP']}{b} "
            f"| {b}{test_fp}{b} "
            f"| {b}{test_fpr}{b} "
            f"| {b}{test_rec}{b} |"
        )
    md_path = OUT / "table_threshold_provenance.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path, csv_path


def main() -> None:
    thresholds, lofo_sweep = load_lofo_sweep()
    test_sweep = load_test_sweep()
    fig_path = make_figure(thresholds, lofo_sweep, test_sweep)
    md_path, csv_path = make_table(thresholds, lofo_sweep, test_sweep)
    print(f"figure: {fig_path}")
    print(f"table : {md_path}")
    print(f"csv   : {csv_path}")
    # quick check
    f1_at_03 = statistics.mean(lofo_sweep[fam][0.30]["F1"] for fam in lofo_sweep)
    f1_at_05 = statistics.mean(lofo_sweep[fam][0.50]["F1"] for fam in lofo_sweep)
    f1_at_085 = statistics.mean(lofo_sweep[fam][0.85]["F1"] for fam in lofo_sweep)
    print(f"\nLOFO mean F1 sensitivity:")
    print(f"  t=0.30 -> {f1_at_03:.4f}")
    print(f"  t=0.50 -> {f1_at_05:.4f}  (delta vs 0.30: {f1_at_05-f1_at_03:+.4f})")
    print(f"  t=0.85 -> {f1_at_085:.4f}  (delta vs 0.30: {f1_at_085-f1_at_03:+.4f})")


if __name__ == "__main__":
    main()
