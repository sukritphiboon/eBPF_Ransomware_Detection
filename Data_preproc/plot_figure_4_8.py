"""Render Figure 4.8 — Akira dilution comparison.

Reads all per-run replay JSONs in results/replay/Akira/, groups them by
binary-hash variant, and overlays the per-chunk Stage 1 probability
trajectories for two cohorts:

  FN-flagged hash:   0ee1d284ed663073 (23 runs, log-spam profile)
  Other Akira:       10 hashes / 114 runs (matched-detection profile)

For each cohort, we compute the per-chunk median and 95% bootstrap CI
across runs, plotting median lines and shaded uncertainty bands.

Output: results/ch4_figures/figure_4_8_akira_dilution.{png,svg}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
REPLAY_DIR = PROJECT / "results" / "replay" / "Akira"
OUT_DIR = PROJECT / "results" / "ch4_figures"
INVENTORY = REPLAY_DIR / "_inventory.json"

FN_HASH = "0ee1d284ed663073"
THRESHOLD = 0.30
N_BOOTSTRAP = 1000
MAX_CHUNKS = 500    # truncate x-axis to first N chunks for readability
SEED = 42


def load_curve(json_path: Path) -> np.ndarray | None:
    """Return per-chunk probability array, padded/truncated to MAX_CHUNKS."""
    with open(json_path) as f:
        d = json.load(f)
    pids = d.get("pids", {})
    if not pids:
        return None
    # Single malware PID per Akira run
    pid_data = next(iter(pids.values()))
    timeline = pid_data.get("timeline", [])
    probs = np.array([t["prob"] for t in timeline], dtype=float)
    return probs


def align_curves(curves: list[np.ndarray], max_len: int) -> np.ndarray:
    """Stack variable-length curves into (n_curves, max_len), forward-filling
    short trajectories with their max-probability (carries detection signal
    after process ended). Curves longer than max_len truncate."""
    out = np.full((len(curves), max_len), np.nan, dtype=float)
    for i, c in enumerate(curves):
        n = min(len(c), max_len)
        out[i, :n] = c[:n]
        if n < max_len and n > 0:
            # Forward-fill with the trajectory's last observed value
            # (process exited; probability would no longer update)
            out[i, n:] = c[:n].max()
    return out


def bootstrap_band(arr: np.ndarray, n_boot: int = N_BOOTSTRAP, ci: float = 95.0):
    """Per-chunk median + bootstrap CI on the median.
    arr: (n_curves, n_chunks). Returns median, lo, hi each of shape (n_chunks,)."""
    rng = np.random.default_rng(SEED)
    n_curves, n_chunks = arr.shape
    median = np.nanmedian(arr, axis=0)
    if n_curves < 3:
        # not enough samples for CI; return zero-width band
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

    print(f"[load] FN group ({FN_HASH}): {len(fn_curves)} curves")
    print(f"[load] TP group (other hashes): {len(tp_curves)} curves")
    if not fn_curves or not tp_curves:
        sys.exit("not enough curves")

    fn_arr = align_curves(fn_curves, MAX_CHUNKS)
    tp_arr = align_curves(tp_curves, MAX_CHUNKS)

    fn_med, fn_lo, fn_hi = bootstrap_band(fn_arr)
    tp_med, tp_lo, tp_hi = bootstrap_band(tp_arr)

    x = np.arange(MAX_CHUNKS)

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)

    # TP (detected) — green
    ax.fill_between(x, tp_lo, tp_hi, color="#2E7D32", alpha=0.20,
                    label=f"Detected (other hashes, n={len(tp_curves)}) — 95% CI")
    ax.plot(x, tp_med, color="#2E7D32", linewidth=2.0, label="Detected — median")

    # FN (missed) — amber
    ax.fill_between(x, fn_lo, fn_hi, color="#E65100", alpha=0.22,
                    label=f"Missed ({FN_HASH}, n={len(fn_curves)}) — 95% CI")
    ax.plot(x, fn_med, color="#E65100", linewidth=2.0, linestyle="--",
            label="Missed — median")

    # Threshold line
    ax.axhline(y=THRESHOLD, color="black", linestyle=":", linewidth=1.2,
               label=f"Stage 1 threshold = {THRESHOLD}")

    ax.set_xlabel("Chunk index (100 tokens per chunk)", fontsize=11)
    ax.set_ylabel("Stage 1 probability", fontsize=11)
    ax.set_title("Akira log-spam dilution\n"
                 f"Hash {FN_HASH}: probability suppressed below threshold by log-token majority",
                 fontsize=12, pad=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, MAX_CHUNKS)
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax.legend(loc="center right", fontsize=9, framealpha=0.95)

    # Annotate the median gap
    gap_chunk = MAX_CHUNKS // 2
    gap_text = (f"At chunk {gap_chunk}:\n"
                f"  Detected median = {tp_med[gap_chunk]:.3f}\n"
                f"  Missed median   = {fn_med[gap_chunk]:.3f}\n"
                f"  Gap = {tp_med[gap_chunk] - fn_med[gap_chunk]:.3f}")
    ax.text(0.02, 0.97, gap_text, transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="gray", alpha=0.85))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "figure_4_8_akira_dilution.png"
    svg_path = OUT_DIR / "figure_4_8_akira_dilution.svg"
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    print(f"[save] {png_path}")
    print(f"[save] {svg_path}")

    # Print summary statistics
    print("\n[summary]")
    print(f"  FN group median max-prob across runs: {np.median([c.max() for c in fn_curves]):.6f}")
    print(f"  TP group median max-prob across runs: {np.median([c.max() for c in tp_curves]):.6f}")
    print(f"  Median chunk count: FN={int(np.median([len(c) for c in fn_curves]))}, "
          f"TP={int(np.median([len(c) for c in tp_curves]))}")


if __name__ == "__main__":
    main()
