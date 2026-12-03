"""Export compact summary data behind Figure 4.8 (Akira log-spam dilution)
for handoff to another Claude session that will redraw/redesign the chart.

Reuses the exact load/align/bootstrap logic from plot_figure_4_8.py so the
numbers are bit-identical to the published figure, but outputs only the
~500-point median/CI arrays (a few KB) instead of the 496MB of raw replay
JSONs.

Output: results/ch4_figures/figure_4_8_data.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
REPLAY_DIR = PROJECT / "results" / "replay" / "Akira"
OUT_DIR = PROJECT / "results" / "ch4_figures"
INVENTORY = REPLAY_DIR / "_inventory.json"

FN_HASH = "0ee1d284ed663073"
THRESHOLD = 0.30
N_BOOTSTRAP = 1000
MAX_CHUNKS = 500
SEED = 42


def load_curve(json_path: Path) -> np.ndarray | None:
    with open(json_path) as f:
        d = json.load(f)
    pids = d.get("pids", {})
    if not pids:
        return None
    pid_data = next(iter(pids.values()))
    timeline = pid_data.get("timeline", [])
    probs = np.array([t["prob"] for t in timeline], dtype=float)
    return probs


def align_curves(curves: list[np.ndarray], max_len: int) -> np.ndarray:
    out = np.full((len(curves), max_len), np.nan, dtype=float)
    for i, c in enumerate(curves):
        n = min(len(c), max_len)
        out[i, :n] = c[:n]
        if n < max_len and n > 0:
            out[i, n:] = c[:n].max()
    return out


def bootstrap_band(arr: np.ndarray, n_boot: int = N_BOOTSTRAP, ci: float = 95.0):
    rng = np.random.default_rng(SEED)
    n_curves, n_chunks = arr.shape
    median = np.nanmedian(arr, axis=0)
    if n_curves < 3:
        return median, median.copy(), median.copy()
    boot_meds = np.empty((n_boot, n_chunks), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_curves, size=n_curves)
        boot_meds[b] = np.nanmedian(arr[idx], axis=0)
    lo = np.nanpercentile(boot_meds, (100 - ci) / 2, axis=0)
    hi = np.nanpercentile(boot_meds, 100 - (100 - ci) / 2, axis=0)
    return median, lo, hi


def main():
    if not INVENTORY.exists():
        sys.exit(f"missing inventory: {INVENTORY}")
    with open(INVENTORY) as f:
        inv = json.load(f)

    fn_curves: list[np.ndarray] = []
    tp_curves: list[np.ndarray] = []
    for run_id, meta in inv.items():
        json_path = REPLAY_DIR / meta["out"]
        if not json_path.exists():
            continue
        curve = load_curve(json_path)
        if curve is None or len(curve) == 0:
            continue
        if meta.get("hash") == FN_HASH:
            fn_curves.append(curve)
        else:
            tp_curves.append(curve)

    if not fn_curves or not tp_curves:
        sys.exit("not enough curves")

    fn_arr = align_curves(fn_curves, MAX_CHUNKS)
    tp_arr = align_curves(tp_curves, MAX_CHUNKS)

    fn_med, fn_lo, fn_hi = bootstrap_band(fn_arr)
    tp_med, tp_lo, tp_hi = bootstrap_band(tp_arr)

    out = {
        "description": "Per-chunk Stage 1 probability, median + 95% bootstrap CI, "
                        "for Akira LOFO fold split into FN cohort (log-spam hash) "
                        "vs TP cohort (other hashes). Chunk = 100 tokens.",
        "x_chunk_index": list(range(MAX_CHUNKS)),
        "threshold": THRESHOLD,
        "detected": {
            "label": f"Detected (other hashes, n={len(tp_curves)})",
            "n_runs": len(tp_curves),
            "median": np.round(tp_med, 6).tolist(),
            "ci_lo": np.round(tp_lo, 6).tolist(),
            "ci_hi": np.round(tp_hi, 6).tolist(),
            "median_max_prob_across_runs": round(float(np.median([c.max() for c in tp_curves])), 6),
            "median_chunk_count": int(np.median([len(c) for c in tp_curves])),
        },
        "missed": {
            "label": f"Missed ({FN_HASH}, n={len(fn_curves)})",
            "hash": FN_HASH,
            "n_runs": len(fn_curves),
            "median": np.round(fn_med, 6).tolist(),
            "ci_lo": np.round(fn_lo, 6).tolist(),
            "ci_hi": np.round(fn_hi, 6).tolist(),
            "median_max_prob_across_runs": round(float(np.median([c.max() for c in fn_curves])), 6),
            "median_chunk_count": int(np.median([len(c) for c in fn_curves])),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "figure_4_8_data.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[save] {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
