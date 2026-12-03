"""Threshold sweep + ROC/PR curves for per-event vs per-chunk detection.

Input:
  results/bench/per_event_vs_chunk100_details.json
    — per-PID records dumped by inference/compare_chunk_vs_event.py.
    Each record has {model, chunk_size, label, max_prob, n_events, mbd3_kb}.

Output:
  thesis/figures/fig_4X_per_event_sweep.png
  thesis/figures/fig_4X_per_event_sweep.svg
  results/bench/per_event_threshold_sweep.json
    — per (model, chunk_size, threshold) TPR/FPR/precision/recall/F1 dump.

Per-event vs per-chunk uses the SAME trained weights — the only difference
is granularity of probability output (every event vs every 100 events).
``max_prob`` per process therefore captures the maximum likelihood at any
point during the trace at that granularity. Sweeping threshold over those
``max_prob`` values gives the ROC/PR comparison "is the chunking choice
costing us discriminability across operating points?".
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_records(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["records"]


def group_records(records: List[dict]) -> Dict[Tuple[str, int], dict]:
    """Group by (model, chunk_size) → {probs:[...], labels:[...]}.

    Skips records with n_events == 0 (no inference happened).
    """
    grouped: Dict[Tuple[str, int], dict] = defaultdict(
        lambda: {"probs": [], "labels": []})
    for r in records:
        if r.get("n_events", 0) <= 0:
            continue
        key = (r["model"], int(r["chunk_size"]))
        grouped[key]["probs"].append(float(r["max_prob"]))
        grouped[key]["labels"].append(int(r["label"]))
    return grouped


def sweep_thresholds(probs: np.ndarray, labels: np.ndarray,
                     thresholds: np.ndarray) -> List[dict]:
    """For each threshold, compute TPR/FPR/precision/recall/F1."""
    out = []
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    for t in thresholds:
        pred = (probs >= t).astype(int)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        tn = int(np.sum((pred == 0) & (labels == 0)))
        tpr = tp / n_pos if n_pos > 0 else 0.0
        fpr = fp / n_neg if n_neg > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tpr
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        out.append({
            "threshold": float(t),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "tpr": tpr, "fpr": fpr,
            "precision": precision, "recall": recall, "f1": f1,
        })
    return out


def auc_trapz(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal AUC; assumes x is sorted ascending."""
    order = np.argsort(x)
    trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapezoid(y[order], x[order]))


def sklearn_aucs(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Return (ROC AUC, average precision) using sklearn — continuous probs,
    not discrete sweep. Falls back to trapezoidal if sklearn missing."""
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        roc = float(roc_auc_score(labels, probs))
        ap = float(average_precision_score(labels, probs))
        return roc, ap
    except ImportError:
        return float("nan"), float("nan")


def plot_curves(grouped: Dict[Tuple[str, int], dict],
                model_order: List[str],
                sweeps: Dict[Tuple[str, int], List[dict]],
                out_path: Path) -> None:
    """2 rows × N cols panel: top=ROC, bottom=PR; one column per model."""
    n_models = len(model_order)
    fig, axes = plt.subplots(2, n_models,
                             figsize=(4 * n_models, 7), squeeze=False)

    style = {
        1:   {"color": "#d62728", "linestyle": "--",
              "linewidth": 1.8, "label": "chunk=1 (per-event)"},
        100: {"color": "#1f77b4", "linestyle": "-",
              "linewidth": 1.8, "label": "chunk=100"},
    }

    for col, model in enumerate(model_order):
        # ROC
        ax_roc = axes[0, col]
        ax_roc.plot([0, 1], [0, 1], color="grey", linestyle=":",
                    linewidth=1.0)
        # PR
        ax_pr = axes[1, col]

        for cs in (1, 100):
            sweep = sweeps.get((model, cs))
            if not sweep:
                continue
            fpr = np.array([s["fpr"] for s in sweep])
            tpr = np.array([s["tpr"] for s in sweep])
            rec = np.array([s["recall"] for s in sweep])
            prec = np.array([s["precision"] for s in sweep])

            # Use sklearn for the headline AUC (continuous probs);
            # falls back to trapezoidal over the discrete sweep
            g = grouped.get((model, cs))
            if g is not None:
                roc_auc, pr_auc = sklearn_aucs(
                    np.array(g["probs"]), np.array(g["labels"]))
                if np.isnan(roc_auc):
                    roc_auc = auc_trapz(fpr, tpr)
                    pr_auc = auc_trapz(rec, prec)
            else:
                roc_auc = auc_trapz(fpr, tpr)
                pr_auc = auc_trapz(rec, prec)

            lbl_roc = f"{style[cs]['label']}  (AUC={roc_auc:.3f})"
            lbl_pr = f"{style[cs]['label']}  (AP={pr_auc:.3f})"

            ax_roc.plot(fpr, tpr,
                        color=style[cs]["color"],
                        linestyle=style[cs]["linestyle"],
                        linewidth=style[cs]["linewidth"],
                        label=lbl_roc, marker="o", markersize=3)
            ax_pr.plot(rec, prec,
                       color=style[cs]["color"],
                       linestyle=style[cs]["linestyle"],
                       linewidth=style[cs]["linewidth"],
                       label=lbl_pr, marker="o", markersize=3)

            # Annotate the t=0.30 operating point
            for s in sweep:
                if abs(s["threshold"] - 0.30) < 1e-6:
                    ax_roc.scatter([s["fpr"]], [s["tpr"]],
                                   color=style[cs]["color"], s=70,
                                   marker="*", edgecolor="black",
                                   zorder=5)
                    ax_pr.scatter([s["recall"]], [s["precision"]],
                                  color=style[cs]["color"], s=70,
                                  marker="*", edgecolor="black",
                                  zorder=5)
                    break

        ax_roc.set_title(f"{model} — ROC (zoomed FPR ≤ 0.10)", fontsize=11)
        ax_roc.set_xlabel("FPR")
        ax_roc.set_ylabel("TPR")
        ax_roc.set_xlim(-0.005, 0.10)
        ax_roc.set_ylim(-0.02, 1.02)
        ax_roc.grid(alpha=0.3)
        ax_roc.legend(loc="lower right", fontsize=8)

        ax_pr.set_title(f"{model} — PR", fontsize=11)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.02)
        ax_pr.grid(alpha=0.3)
        ax_pr.legend(loc="lower left", fontsize=8)

    fig.suptitle("Per-event (chunk=1) vs per-chunk (chunk=100) — "
                 "threshold sweep\n★ marks the deployment threshold (0.30)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    svg = out_path.with_suffix(".svg")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}", flush=True)
    print(f"[save] {svg}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path,
                        default=ROOT / "results/bench/per_event_vs_chunk100_details.json")
    parser.add_argument("--sweep-json", type=Path,
                        default=ROOT / "results/bench/per_event_threshold_sweep.json")
    parser.add_argument("--out-fig", type=Path,
                        default=ROOT / "thesis/figures/fig_4X_per_event_sweep.png")
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="Override threshold list (default: 0.05..0.95 step 0.05)")
    parser.add_argument("--model-order", type=str, nargs="+",
                        default=["Final", "Akira", "SougoLock", "HelloKitty"])
    args = parser.parse_args()

    records = load_records(args.input)
    grouped = group_records(records)
    print(f"[load] {len(records)} records, "
          f"{len(grouped)} (model, chunk_size) groups", flush=True)

    if args.thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.00, 0.05), 3)
    else:
        thresholds = np.array(sorted(args.thresholds))

    sweeps: Dict[Tuple[str, int], List[dict]] = {}
    flat_dump: List[dict] = []
    for (model, cs), g in grouped.items():
        probs = np.array(g["probs"])
        labels = np.array(g["labels"])
        n_pos = int(np.sum(labels == 1))
        n_neg = int(np.sum(labels == 0))
        if n_pos == 0 or n_neg == 0:
            print(f"[skip] {model} chunk={cs} — labels n_pos={n_pos} "
                  f"n_neg={n_neg}", flush=True)
            continue
        sweep = sweep_thresholds(probs, labels, thresholds)
        sweeps[(model, cs)] = sweep
        for s in sweep:
            flat_dump.append({"model": model, "chunk_size": cs, **s})
        print(f"[sweep] {model} chunk={cs}  n_pos={n_pos} n_neg={n_neg}",
              flush=True)

    args.sweep_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.sweep_json, "w", encoding="utf-8") as f:
        json.dump({"thresholds": thresholds.tolist(),
                   "rows": flat_dump}, f, indent=1)
    print(f"[save] {args.sweep_json}", flush=True)

    # Only keep models that actually have data
    present = {m for (m, _) in sweeps.keys()}
    model_order = [m for m in args.model_order if m in present]
    if not model_order:
        print("[error] no models with both positive and negative examples — "
              "nothing to plot")
        return
    plot_curves(grouped, model_order, sweeps, args.out_fig)


if __name__ == "__main__":
    main()
