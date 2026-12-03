"""Render the per-epoch train/val loss curve for the final model training.

Source: ML_Pipeline/logs/final_model/final_epoch{1..10}.pth (user-recovered
from /MyDrive/model/ckpt_final/ on 2026-05-27). Each per-epoch ckpt
contains `train_loss` + `val_loss` as written by lofo_pipeline.py:1355.

Output:
  results/ch4_figures/figure_final_training_curve.{png,svg}

Run:
  uv run python Data_preproc/plot_final_training_curve.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "ML_Pipeline" / "logs" / "final_model"
OUT_DIR = ROOT / "results" / "ch4_figures"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    epochs, train_losses, val_losses = [], [], []
    for f in sorted(CKPT_DIR.glob("final_epoch*.pth"),
                    key=lambda p: int(p.stem.replace("final_epoch", ""))):
        n = int(f.stem.replace("final_epoch", ""))
        c = torch.load(f, map_location="cpu", weights_only=False)
        epochs.append(n)
        train_losses.append(c["train_loss"])
        val_losses.append(c["val_loss"])

    best = torch.load(CKPT_DIR / "final_best.pth", map_location="cpu", weights_only=False)
    best_epoch = best["epoch"]
    best_val = best["best_val_loss"]

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=200)

    ax.plot(epochs, train_losses, color="#1565C0", linewidth=2.0, marker="o",
            markersize=5, label="Train loss")
    ax.plot(epochs, val_losses, color="#E65100", linewidth=2.0, marker="s",
            markersize=5, label="Validation loss")

    ax.axvline(best_epoch, color="#2E7D32", linestyle=":", linewidth=1.5,
               label=f"Best ckpt (epoch {best_epoch}, val = {best_val:.4f})")
    ax.axhline(best_val, color="#2E7D32", linestyle=":", linewidth=0.8, alpha=0.5)

    # Shade the over-fit region (epoch > best_epoch where val rises)
    ax.axvspan(best_epoch, max(epochs), color="#FFCDD2", alpha=0.25,
               label="Over-fit region (val rising)")

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (BCE)", fontsize=11)
    ax.set_yscale("log")
    ax.set_title("Final model training curve — best ckpt at epoch 7 (val = 0.0086)\n"
                 "Training ran the full 10-epoch budget; epochs 8–10 over-fit "
                 "(val 0.0086 → 0.0194) but best-ckpt save preserved epoch 7",
                 fontsize=10.5, pad=8)
    ax.set_xticks(epochs)
    ax.grid(True, which="both", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

    plt.tight_layout()
    png = OUT_DIR / "figure_final_training_curve.png"
    svg = OUT_DIR / "figure_final_training_curve.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)

    from PIL import Image
    img = Image.open(png)
    print(f"[save] {png.relative_to(ROOT)}  ({img.size[0]} x {img.size[1]} px)")
    print(f"[save] {svg.relative_to(ROOT)}")

    # Print the table for verification
    print()
    print("Per-epoch loss trajectory:")
    print(f"  ep   train_loss    val_loss    marker")
    for i, (e, t, v) in enumerate(zip(epochs, train_losses, val_losses)):
        marker = " <-- BEST (deployed)" if e == best_epoch else ""
        if e > best_epoch:
            marker = " (over-fit)"
        print(f"  {e:2d}   {t:.6f}    {v:.6f}{marker}")


if __name__ == "__main__":
    main()
