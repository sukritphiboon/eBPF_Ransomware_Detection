"""Per-family confusion matrix + ROC curve figures for Chapter 4.

Consumes each `<Family>.json` under --in-dir (must contain labels/probs
arrays written by lofo_pipeline.run_lofo_fold) and produces:
    confusion_matrices/<Family>.png
    roc_curves/<Family>.png

Example:
    python ML_Pipeline/evaluation/lofo_plots.py \
        --in-dir ML_Pipeline/logs/lofo_v478 \
        --out-dir ML_Pipeline/logs/lofo_v478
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

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 10


def _plot_cm(labels, preds, family: str, mdr: float, path: Path) -> None:
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.2, 2.8), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Benign", "Malware"])
    ax.set_yticks([0, 1], ["Benign", "Malware"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"LOFO {family}  MDR={mdr:.1f}%")
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color=txt_color, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_roc(labels, probs, family: str, auc: float, path: Path) -> None:
    if len(set(labels)) < 2:
        return
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(3.2, 2.8), dpi=200)
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", linewidth=1.5)
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.7)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"LOFO {family} ROC")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    cm_dir = out_dir / "confusion_matrices"
    roc_dir = out_dir / "roc_curves"
    cm_dir.mkdir(parents=True, exist_ok=True)
    roc_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(in_dir.glob("*.json")):
        if path.name.startswith("aggregate"):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        family = data.get("family", path.stem)
        labels = data.get("labels")
        preds = data.get("preds")
        probs = data.get("probs")
        mdr = data.get("metrics", {}).get("MDR", 0.0)
        auc = data.get("metrics", {}).get("AUC", 0.0)
        if labels is None or preds is None or probs is None:
            print(f"  [SKIP] {family}: missing labels/preds/probs")
            continue
        _plot_cm(labels, preds, family, mdr, cm_dir / f"{family}.png")
        _plot_roc(labels, probs, family, auc, roc_dir / f"{family}.png")
        print(f"  [OK] {family}  CM+ROC")

    print(f"[DONE] -> {cm_dir} + {roc_dir}")


if __name__ == "__main__":
    main()
