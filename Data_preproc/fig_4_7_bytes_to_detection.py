"""Pooled all-family per-process bytes-to-detection distribution (thesis Fig 4.8).

Single-panel histogram (author decision 2026-06-11): one bar per log-decade of
cumulative WRITE bytes written before the FIRST alert, pooled across every
detected process in all 14 LOFO folds. Supports the section 4.5 observation that
bytes-to-detection is right-skewed and spans several orders of magnitude — now
generalised beyond the Akira-dominated interim figure (was n=112, 110 from Akira;
now n=461 across 13 detecting families).

Source:
  ML_Pipeline/logs/lofo_merged/per_process_mbd3_<Family>.json
    (per-process sidecars produced by ML_Pipeline/evaluation/export_per_process_mbd3.py;
     gate-verified: each fold's P75 reproduces metrics.MBD3_KB exactly, TP/FN match
     the LOFO 14/14 table.)

Outputs:
  results/ch4_figures/figure_4_8_bytes_to_detection.{png,svg}

Run:
  uv run python Data_preproc/fig_4_7_bytes_to_detection.py

Notes:
  - No "Figure 4.8" baked into the image — the number lives only in the Word
    caption (CLAUDE.md figure-number rule; survives renumbering).
  - 33 processes (29 Guunra rename-only + 4 Akira) are detected at 0 WRITE bytes
    (before any payload write). log10 cannot place 0, so they are reported as an
    annotated left-edge group rather than silently dropped.
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
OUT = ROOT / "results" / "ch4_figures"
OUT.mkdir(exist_ok=True)


def collect() -> tuple[list[float], dict[str, list[float]]]:
    """Pooled detected per-process MBD (KB) + per-family lists, from the sidecars."""
    pooled: list[float] = []
    by_family: dict[str, list[float]] = {}
    for fp in sorted(glob.glob(str(LOFO_DIR / "per_process_mbd3_*.json"))):
        d = json.loads(Path(fp).read_text())
        det = [x for x in d["per_process_mbd3_kb"] if x is not None]
        if det:
            by_family[d["family"]] = det
            pooled.extend(det)
    return pooled, by_family


def _fmt(kb: float) -> str:
    if kb >= 1_048_576:
        return f"{kb / 1_048_576:.1f} GB"
    if kb >= 1024:
        return f"{kb / 1024:.0f} MB"
    if kb >= 1:
        return f"{kb:.0f} KB"
    return f"{kb*1024:.0f} B"


def main() -> None:
    pooled, by_family = collect()
    arr = np.array(pooled, dtype=float)
    n_total = len(arr)
    n_zero = int((arr == 0).sum())
    pos = arr[arr > 0]

    # Percentiles over ALL detected processes (the honest pooled distribution).
    p25, p50, p75, p90 = (float(np.percentile(arr, q)) for q in (25, 50, 75, 90))

    # Landscape single panel; aspect ~1.71 (matches the prior embedded image so the
    # re-embed is a near drop-in despite the 2-panel -> 1-panel redesign).
    fig, ax = plt.subplots(1, 1, figsize=(11.5, 6.7))
    fig.suptitle("Per-process bytes-to-detection distribution (pooled across all families)",
                 fontsize=14, fontweight="bold")

    log_kb = np.log10(pos)
    lo, hi = np.floor(log_kb.min()), np.ceil(log_kb.max())
    bins = np.linspace(lo, hi, 28)
    ax.hist(log_kb, bins=bins, alpha=0.75, color="tab:blue",
            edgecolor="black", linewidth=0.5)

    # Percentile guide lines (all > 0 so they sit on the log axis).
    ax.axvline(np.log10(p25), color="tab:green", linestyle=":", lw=2,
               label=f"P25 = {_fmt(p25)}")
    ax.axvline(np.log10(p50), color="black", linestyle="--", lw=2,
               label=f"median = {_fmt(p50)}")
    ax.axvline(np.log10(p75), color="tab:red", linestyle=":", lw=2,
               label=f"P75 = {_fmt(p75)}")

    # The 0-byte detections cannot live on a log axis — call them out explicitly.
    if n_zero:
        ax.text(0.015, 0.97,
                f"+ {n_zero} processes detected at 0 WRITE bytes\n"
                f"(29 Guunra rename-only + 4 Akira; pre-payload)\n"
                f"not shown on log axis",
                transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="#fff7e6", ec="#d97706"))

    # Readable decade ticks (KB / MB / GB).
    ticks = list(range(int(lo), int(hi) + 1))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt(10.0 ** t) for t in ticks], rotation=30)
    ax.set_xlabel("Cumulative WRITE bytes before first alert (log scale)")
    ax.set_ylabel("Number of processes")
    ax.set_title(
        f"n = {n_total} detected processes across {len(by_family)} families  "
        f"(span: {_fmt(pos.min())} to {_fmt(pos.max())})",
        fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    png_path = OUT / "figure_4_8_bytes_to_detection.png"
    svg_path = OUT / "figure_4_8_bytes_to_detection.svg"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    from PIL import Image
    w, h = Image.open(png_path).size
    print(f"figure: {png_path}  ({w}x{h}, aspect {w/h:.2f})")
    print(f"\nPooled: n_total={n_total}  n_zero={n_zero}  n_positive={len(pos)}")
    print(f"  P25={_fmt(p25)}  median={_fmt(p50)}  P75={_fmt(p75)}  P90={_fmt(p90)}")
    print(f"  span(positive) {_fmt(pos.min())} .. {_fmt(pos.max())}")
    print("\nPer-family detected counts (for the caption / §4.5 prose):")
    for fam in sorted(by_family):
        a = np.array(by_family[fam])
        z = int((a == 0).sum())
        zt = f"  [{z} at 0 B]" if z else ""
        print(f"  {fam:12s} n={len(a):3d}  P75={_fmt(float(np.percentile(a,75)))}{zt}")


if __name__ == "__main__":
    main()
