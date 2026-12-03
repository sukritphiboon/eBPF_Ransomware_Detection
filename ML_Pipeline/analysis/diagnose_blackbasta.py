"""Full BlackBasta diagnostic — probability distribution + threshold sweep.

Reads ML_Pipeline/logs/lofo_v478/BlackBasta.json and produces:
  A. prob distribution: TP vs FN (malware) vs FP vs TN (benign)
  B. threshold sweep from 0.02 to 0.40 (step 0.02) -> per-threshold
     TP/FN/FP/TN/Recall/MDR/Precision

Output: results/v478_eda/blackbasta_diagnostic.md (+ .csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _distribution_summary(vals: np.ndarray) -> Dict:
    if len(vals) == 0:
        return {"n": 0}
    return {
        "n": int(len(vals)),
        "min": round(float(vals.min()), 4),
        "p25": round(float(np.percentile(vals, 25)), 4),
        "median": round(float(np.median(vals)), 4),
        "p75": round(float(np.percentile(vals, 75)), 4),
        "max": round(float(vals.max()), 4),
        "mean": round(float(vals.mean()), 4),
    }


def _bin_counts(vals: np.ndarray, edges: List[float]) -> List[int]:
    counts = [0] * (len(edges) - 1)
    for v in vals:
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                break
        else:
            if v >= edges[-1]:
                counts[-1] += 1
    return counts


def _threshold_sweep(labels: np.ndarray, probs: np.ndarray,
                     thresholds: List[float]) -> List[Dict]:
    rows = []
    n_mw = int((labels == 1).sum())
    n_be = int((labels == 0).sum())
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        recall = tp / max(n_mw, 1)
        precision = tp / max(tp + fp, 1)
        rows.append({
            "threshold": round(t, 3),
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "MDR_pct": round(100 * fn / max(n_mw, 1), 2),
            "FP_rate_pct": round(100 * fp / max(n_be, 1), 4),
        })
    return rows


def _detect_baseline_threshold(labels: np.ndarray,
                               probs: np.ndarray) -> float:
    """Threshold that ties the reported metrics in the JSON."""
    # Reported: TP=4 FN=26 at some threshold. Find it.
    reported_tp = 4
    for t in np.linspace(0.01, 0.50, 50):
        tp = int(((probs >= t) & (labels == 1)).sum())
        if tp == reported_tp:
            return float(t)
    return 0.30  # fallback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path,
                    default=Path("ML_Pipeline/logs/lofo_v478/BlackBasta.json"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/v478_eda"))
    args = ap.parse_args()

    if not args.json.exists():
        print(f"[error] {args.json} not found")
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(args.json.read_text())
    labels = np.asarray(data["labels"], dtype=int)
    probs = np.asarray(data["probs"], dtype=float)
    metrics = data["metrics"]

    mw_probs = probs[labels == 1]
    be_probs = probs[labels == 0]
    print(f"Loaded: family={data['family']}  "
          f"n={len(labels)}  malware={len(mw_probs)}  benign={len(be_probs)}")
    print(f"Reported metrics: {metrics}")

    # Part A: distribution summary
    summ_mw = _distribution_summary(mw_probs)
    summ_be = _distribution_summary(be_probs)

    # Split malware by predicted class at reported threshold (~0.30)
    preds = (probs >= 0.30).astype(int)
    tp_mask = (preds == 1) & (labels == 1)
    fn_mask = (preds == 0) & (labels == 1)
    tp_probs = probs[tp_mask]
    fn_probs = probs[fn_mask]
    summ_tp = _distribution_summary(tp_probs)
    summ_fn = _distribution_summary(fn_probs)

    # Bin counts for histogram-ish display
    edges = [0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
             0.40, 0.50, 0.70, 0.90, 1.01]
    mw_bins = _bin_counts(mw_probs, edges)
    be_bins = _bin_counts(be_probs, edges)
    fn_bins = _bin_counts(fn_probs, edges)
    tp_bins = _bin_counts(tp_probs, edges)

    # Part B: threshold sweep
    thresholds = [round(t, 3) for t in np.arange(0.02, 0.42, 0.02)]
    sweep = _threshold_sweep(labels, probs, thresholds)

    # Write markdown
    md = args.out_dir / "blackbasta_diagnostic.md"
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("# BlackBasta LOFO — Diagnostic Report\n\n")
        fh.write(f"Source: `{args.json}`  "
                 f"(decision threshold 0.30, full test set)\n\n")
        fh.write("## Reported metrics (threshold=0.30)\n")
        for k, v in metrics.items():
            fh.write(f"- {k}: {v}\n")

        fh.write("\n## A. Probability distribution\n\n")
        fh.write("### Malware vs benign (all test processes)\n\n")
        fh.write("| Group | n | min | p25 | median | p75 | max | mean |\n")
        fh.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for label, s in [("Malware (all 30)", summ_mw),
                         ("Benign (all 3573)", summ_be)]:
            fh.write(
                f"| {label} | {s['n']} | {s['min']} | {s['p25']} | "
                f"{s['median']} | {s['p75']} | {s['max']} | {s['mean']} |\n"
            )

        fh.write("\n### Malware split by model prediction\n\n")
        fh.write("| Group | n | min | p25 | median | p75 | max | mean |\n")
        fh.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for label, s in [("TP malware (4)", summ_tp),
                         ("FN malware (26)", summ_fn)]:
            fh.write(
                f"| {label} | {s['n']} | {s['min']} | {s['p25']} | "
                f"{s['median']} | {s['p75']} | {s['max']} | {s['mean']} |\n"
            )

        fh.write("\n### Prob binning (counts per prob range)\n\n")
        fh.write("| Range | Malware | Benign | TP (≥0.30) | FN (<0.30) |\n")
        fh.write("|---|---:|---:|---:|---:|\n")
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            fh.write(
                f"| [{lo:.2f}, {hi:.2f}) | {mw_bins[i]} | {be_bins[i]} | "
                f"{tp_bins[i]} | {fn_bins[i]} |\n"
            )

        fh.write("\n## B. Threshold sweep\n\n")
        fh.write(
            "Lower threshold = catch more malware (recall ↑) at cost "
            "of more false positives on benign (FP rate ↑).  "
            "Numbers below show what BlackBasta's test set would look "
            "like at each threshold without retraining.\n\n"
        )
        fh.write(
            "| Threshold | TP | FN | FP | TN | Recall | "
            "Precision | MDR % | FP rate % |\n"
        )
        fh.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in sweep:
            fh.write(
                f"| {r['threshold']} | {r['TP']} | {r['FN']} | "
                f"{r['FP']} | {r['TN']} | {r['recall']} | "
                f"{r['precision']} | {r['MDR_pct']} | "
                f"{r['FP_rate_pct']} |\n"
            )

        # Interpretation summary
        fh.write("\n## Interpretation\n\n")
        # Find threshold where MDR falls below 50%, 20%, 0%
        pick = {}
        for target in [50.0, 20.0, 10.0, 0.0]:
            for r in sweep:
                if r["MDR_pct"] <= target:
                    pick[target] = r
                    break
        lines = []
        for target, r in pick.items():
            lines.append(
                f"- To achieve **MDR ≤ {target:.0f} %**, set threshold "
                f"≤ **{r['threshold']}** (catches {r['TP']}/30 malware "
                f"at cost of {r['FP']} FP / {r['FP'] + r['TN']} benign, "
                f"FP rate {r['FP_rate_pct']:.3f} %)."
            )
        if not lines:
            lines.append(
                "- MDR > 0 at every threshold: at least one malware "
                "process has prob exactly 0 and cannot be caught "
                "by any threshold."
            )
        for ln in lines:
            fh.write(ln + "\n")

        # Headline diagnostic
        fn_at_zero_band = sum(
            c for c, (lo, hi) in zip(fn_bins, zip(edges, edges[1:]))
            if hi <= 0.05
        )
        fn_near_thr = sum(
            c for c, (lo, hi) in zip(fn_bins, zip(edges, edges[1:]))
            if 0.15 <= lo and hi <= 0.30
        )
        fh.write(
            f"\n**Key diagnostic:** of the 26 FN malware processes, "
            f"{fn_at_zero_band} have prob < 0.05 (model fully blind) "
            f"and {fn_near_thr} have prob in [0.15, 0.30) "
            f"(borderline — catchable with a lower threshold).\n"
        )

    # Also write sweep CSV for further plotting
    with open(args.out_dir / "blackbasta_threshold_sweep.csv", "w",
              encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweep[0].keys()))
        w.writeheader()
        w.writerows(sweep)

    print(f"\n[done] -> {md}")
    print(f"[done] -> {args.out_dir / 'blackbasta_threshold_sweep.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
