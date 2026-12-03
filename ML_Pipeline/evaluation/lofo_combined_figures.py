"""Combined per-family ROC + Confusion-Matrix figures for thesis Chapter 4.

Produces a single PNG with a 4x4 grid showing all 14 families (or whatever
subset has finished training).  Missing families are rendered as a labelled
"Pending" placeholder so the layout is stable across partial runs.

Outputs:
    <out-dir>/figure_4_1_roc_per_family.png
    <out-dir>/figure_4_2_cm_per_family.png

Example:
    python ML_Pipeline/evaluation/lofo_combined_figures.py \
        --in-dir ML_Pipeline/logs/lofo_merged \
        --out-dir results/ch4_figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

# 14-family canonical order (matches Table 3.3 / 4.2)
FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra",
    "HelloKitty", "IceFire", "Lockbit", "Monti",
    "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 9


def _load(in_dir: Path, fam: str):
    p = in_dir / f"{fam}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def _placeholder(ax, fam: str):
    ax.text(0.5, 0.5, f"{fam}\n(pending)",
            ha="center", va="center", fontsize=10,
            color="gray", style="italic",
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("lightgray")


def _roc_subplot(ax, fam: str, data: dict | None):
    if data is None:
        _placeholder(ax, fam)
        return
    labels = np.asarray(data["labels"])
    probs = np.asarray(data["probs"])
    auc = data["metrics"]["AUC"]
    if len(set(labels.tolist())) < 2:
        _placeholder(ax, fam)
        return
    fpr, tpr, _ = roc_curve(labels, probs)
    ax.plot(fpr, tpr, linewidth=1.4, color="steelblue")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{fam}\nAUC={auc:.4f}", fontsize=9)
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.tick_params(labelsize=7)


def _cm_subplot(ax, fam: str, data: dict | None, vmax: int):
    if data is None:
        _placeholder(ax, fam)
        return
    m = data["metrics"]
    cm = np.array([[m["TN"], m["FP"]],
                   [m["FN"], m["TP"]]])
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Bn", "Mw"], fontsize=7)
    ax.set_yticklabels(["Bn", "Mw"], fontsize=7)
    mdr = m["MDR"]
    ax.set_title(f"{fam}\nMDR={mdr:.1f}%", fontsize=9)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > vmax * 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color=color, fontsize=8)


def _shared_xy_labels(fig, xlabel: str, ylabel: str):
    fig.text(0.5, 0.04, xlabel, ha="center", fontsize=11)
    fig.text(0.04, 0.5, ylabel, va="center", rotation="vertical", fontsize=11)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all
    data = {fam: _load(in_dir, fam) for fam in FAMILIES}
    n_done = sum(1 for v in data.values() if v is not None)
    print(f"Loaded {n_done}/{len(FAMILIES)} families from {in_dir}")
    for fam, v in data.items():
        status = "OK" if v else "pending"
        if v:
            mdr = v["metrics"]["MDR"]
            auc = v["metrics"]["AUC"]
            print(f"  {fam:12s} {status}  MDR={mdr:.2f}  AUC={auc:.4f}")
        else:
            print(f"  {fam:12s} {status}")

    # === Figure 4.1: ROC grid (4x4) ===
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), dpi=150)
    for idx, fam in enumerate(FAMILIES):
        ax = axes.flat[idx]
        _roc_subplot(ax, fam, data[fam])
    # blank the trailing 2 cells
    for idx in range(len(FAMILIES), 16):
        axes.flat[idx].axis("off")
    _shared_xy_labels(fig, "False Positive Rate", "True Positive Rate")
    fig.suptitle("Figure 4.1  Per-family ROC curves (LOFO test sets)",
                 fontsize=12, y=0.98)
    fig.tight_layout(rect=[0.05, 0.05, 1, 0.96])
    out1 = out_dir / "figure_4_1_roc_per_family.png"
    fig.savefig(out1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out1}")

    # === Figure 4.2: CM grid (4x4), shared colour scale ===
    vmax = max((max(v["metrics"]["TN"], v["metrics"]["TP"],
                    v["metrics"]["FP"], v["metrics"]["FN"])
                for v in data.values() if v), default=1)
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), dpi=150)
    for idx, fam in enumerate(FAMILIES):
        ax = axes.flat[idx]
        _cm_subplot(ax, fam, data[fam], vmax=vmax)
    for idx in range(len(FAMILIES), 16):
        axes.flat[idx].axis("off")
    _shared_xy_labels(fig, "Predicted", "True")
    fig.suptitle("Figure 4.2  Per-family confusion matrices "
                 "(threshold = 0.30)", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0.05, 0.05, 1, 0.96])
    out2 = out_dir / "figure_4_2_cm_per_family.png"
    fig.savefig(out2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    main()
