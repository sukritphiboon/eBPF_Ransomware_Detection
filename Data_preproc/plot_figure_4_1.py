"""Figure 4.1 — Per-family ROC curves, 4x4 grid over the 14 LOFO holdouts.

Reads each per-family LOFO result JSON (labels + probs), computes the ROC
curve via sklearn.metrics.roc_curve, and renders a 4x4 panel grid with
one curve per family. Each panel annotates the family name + AUC point
estimate. The last two cells (positions 15, 16) are left blank because
the 14 families fit in 14 of the 16 grid slots.

Output:
  results/ch4_figures/figure_4_1_roc_per_family.png  (1700 x 1700 @ 200 dpi)
  results/ch4_figures/figure_4_1_roc_per_family.svg

Run:
  uv run python Data_preproc/plot_figure_4_1.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
OUT_DIR = ROOT / "results" / "ch4_figures"

# Render families in alphabetical order (matches Table 4.6 row order).
FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]


def load(family: str) -> tuple[np.ndarray, np.ndarray, float]:
    d = json.loads((LOFO_DIR / f"{family}.json").read_text())
    labels = np.asarray(d["labels"], dtype=int)
    probs = np.asarray(d["probs"], dtype=float)
    m = d.get("metrics", {})
    auc = float(m.get("AUC", 0.0))
    return labels, probs, auc


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 4, figsize=(8.5, 8.5), dpi=200,
                             sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for ax in axes_flat:
        # Diagonal reference line on every panel
        ax.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=0.8)

    for idx, fam in enumerate(FAMILIES):
        ax = axes_flat[idx]
        labels, probs, auc = load(fam)

        if labels.sum() == 0 or labels.sum() == len(labels):
            # Degenerate single-class fold — should not happen but guard
            ax.set_title(f"{fam}  (n/a)", fontsize=9)
            ax.set_facecolor("#FAFAFA")
            continue

        fpr, tpr, _ = roc_curve(labels, probs)
        # Highlight SougoLock specifically (the one failure case) in a
        # distinct colour so the reader's eye lands on it; all others use
        # the same neutral colour to avoid implying meaningful per-family
        # contrast.
        if fam == "SougoLock":
            colour = "#C62828"  # red — known under-target
        elif auc < 0.99:
            colour = "#EF6C00"  # orange — under-target (Akira, HelloKitty)
        else:
            colour = "#1565C0"  # blue — at-target (>= 0.99)

        ax.plot(fpr, tpr, color=colour, linewidth=1.5)
        ax.fill_between(fpr, 0, tpr, color=colour, alpha=0.10)

        ax.set_title(f"{fam}  AUC = {auc:.4f}", fontsize=9, pad=3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.4)

    # Hide the two unused cells (positions 14 and 15)
    for idx in range(len(FAMILIES), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Y-label on the outer left column.
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate", fontsize=9)
    # X-label + ticks on the BOTTOM-MOST VISIBLE panel of EACH column. With 14
    # families in a 4x4 grid, columns 2 & 3 end at row 2 (their row-3 cell is blank),
    # so a plain axes[-1, :] loop + sharex strips the x ticks/label from RansomEXX
    # and Royal. Re-enable them on the last filled panel of every column.
    ncols = axes.shape[1]
    for c in range(ncols):
        filled = [r * ncols + c for r in range(axes.shape[0]) if r * ncols + c < len(FAMILIES)]
        if not filled:
            continue
        bottom = axes_flat[filled[-1]]
        bottom.tick_params(axis="x", labelbottom=True, labelsize=7)
        bottom.set_xlabel("False positive rate", fontsize=9)

    fig.suptitle(
        "Per-family ROC curves over the 14 LOFO holdouts",
        fontsize=11, y=0.995,
    )

    # Leave room for the suptitle without using bbox_inches="tight"
    # (which caused Fig 4.7 to balloon to 213 MP — see commit 9a35d36).
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    png = OUT_DIR / "figure_4_1_roc_per_family.png"
    svg = OUT_DIR / "figure_4_1_roc_per_family.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)

    # Verify dimensions
    from PIL import Image
    img = Image.open(png)
    w, h = img.size
    print(f"[save] {png.relative_to(ROOT)}  ({w} x {h} px, {png.stat().st_size/1024:.0f} KB)")
    print(f"[save] {svg.relative_to(ROOT)}  ({svg.stat().st_size/1024:.0f} KB)")

    # Print AUC summary for cross-reference with Table 4.6
    print()
    print("AUC summary (cross-check with Table 4.6):")
    for fam in FAMILIES:
        labels, probs, auc = load(fam)
        print(f"  {fam:15s}  AUC = {auc:.4f}  (n = {len(labels):,}, n_pos = {labels.sum()})")


if __name__ == "__main__":
    main()
