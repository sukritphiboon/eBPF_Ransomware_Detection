"""Render Figures 4.4 / 4.5 / 4.6 — single-trace replay timelines.

(Filenames match the thesis figure numbers. Internal ids were 4_3/4_4/4_5 before
the Ch4 renumber; they are now 4_4/4_5/4_6 to match Figs 4.4/4.5/4.6.)

Each figure shows ONE representative malware run with:
  - Per-chunk Stage 1 probability (left y-axis)
  - Cumulative WRITE bytes (right y-axis, log scale)
  - Vertical line at first-alert chunk (chunk where prob crossed threshold)
  - Threshold line at 0.30
  - Compact opcode-mix annotation showing the dominant cluster

Figures:
  4.4  BlackBasta — encryption-dominant cluster, immediate detection
  4.5  Nitrogen   — burst-structured encryption, immediate detection on first-write
  4.6  Akira      — Akira-0ee1d284 (FN variant from §4.7.1) — prob never crosses
                    threshold, illustrating the log-spam dilution failure mode

Output: results/ch4_figures/figure_4_{4,5,6}_<family>_replay.{png,svg}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT / "results" / "ch4_figures"
THRESHOLD = 0.30
MAX_CHUNKS_DEFAULT = 400  # x-axis truncation for readability

FIGURES = [
    {
        "id": "4_4",
        "family": "BlackBasta",
        "replay_json": PROJECT / "results" / "replay" / "BlackBasta" / "RUN_BlackBasta_Set1_035144.json",
        "label": "BlackBasta encryption-dominant trace",
        "subtitle": "Small-chunk in-place encryption; detection at chunk 0 (33 KB)",
        "max_chunks": 200,
    },
    {
        "id": "4_5",
        "family": "Nitrogen",
        "replay_json": PROJECT / "results" / "replay" / "Nitrogen" / "RUN_MIXED_Nitrogen_Set1_191514.json",
        "label": "Nitrogen burst-structured encryption trace",
        "subtitle": "Medium-chunk encryption; detection at chunk 0 (639 KB)",
        "max_chunks": 200,
    },
    {
        "id": "4_6",
        "family": "Akira",
        "replay_json": PROJECT / "results" / "replay" / "Akira" / "RUN_Akira_Set1_104107.json",
        "label": "Akira 0ee1d284ed663073 (log-spam FN variant)",
        "subtitle": "Probability never crosses threshold across 15,000+ chunks (log-spam dilution; §4.7.1)",
        "max_chunks": 500,
    },
]


def render(fig_spec):
    with open(fig_spec["replay_json"]) as f:
        d = json.load(f)
    pid_data = next(iter(d["pids"].values()))
    timeline = pid_data["timeline"]
    if not timeline:
        print(f"  [skip] {fig_spec['id']}: empty timeline")
        return
    max_chunks = min(len(timeline), fig_spec["max_chunks"])
    timeline = timeline[:max_chunks]

    chunks = np.arange(len(timeline))
    probs = np.array([t["prob"] for t in timeline])
    cum_w = np.array([t["cum_write_bytes"] for t in timeline]) / 1024.0  # KB

    # Opcode mix (aggregate first few chunks)
    early = timeline[:min(50, len(timeline))]
    opc = {"WRITE": 0, "READ": 0, "RENAME": 0, "OTHER": 0}
    for t in early:
        for k, v in (t.get("ops") or {}).items():
            opc[k] = opc.get(k, 0) + v
    tot = sum(opc.values()) or 1
    opc_pct = {k: 100 * v / tot for k, v in opc.items()}

    fig, ax1 = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax2 = ax1.twinx()

    # Probability (left axis, linear 0-1)
    p_line = ax1.plot(chunks, probs, color="#1565C0", linewidth=1.8,
                       label="Stage 1 probability", zorder=3)[0]
    ax1.axhline(y=THRESHOLD, color="black", linestyle=":", linewidth=1.2,
                label=f"Threshold = {THRESHOLD}")

    # Cumulative WRITE bytes (right axis, log)
    cw_safe = np.maximum(cum_w, 1e-3)  # avoid log(0)
    w_line = ax2.plot(chunks, cw_safe, color="#E65100", linewidth=1.6,
                       linestyle="--", alpha=0.85,
                       label="Cumulative WRITE (KB)")[0]
    ax2.set_yscale("log")
    # Force a labelled decade tick at every 10^k spanned by the data (matplotlib's
    # default shows only one when the range is narrow).
    import math
    _lo = max(1.0, float(cw_safe.min())); _hi = float(cw_safe.max())
    _d0, _d1 = math.floor(math.log10(_lo)), math.ceil(math.log10(_hi))
    ax2.set_ylim(10.0 ** _d0, 10.0 ** _d1)
    ax2.set_yticks([10.0 ** k for k in range(_d0, _d1 + 1)])

    # First-alert marker
    first_alert = pid_data.get("first_alert_chunk")
    if first_alert is not None and first_alert < len(timeline):
        # Solid green VERTICAL detection line at the first-alert chunk.
        ax1.axvline(x=first_alert, color="#2E7D32", linestyle="-",
                    linewidth=2.2, alpha=0.9,
                    label=f"Vertical First Alert line @ chunk {first_alert}")
        mbd3 = pid_data.get("mbd3_kb")
        if mbd3 is not None:
            # Per-trace bytes at first alert (NOT MBD3 — MBD3 is a fold-level P75 statistic).
            # Text sits in the upper white space (above the orange curve), slightly right of
            # the green line; a single BLACK arrow points down to the top of that line.
            tx = first_alert + 0.10 * len(timeline)
            # Point at the Stage-1 probability curve at the first-alert chunk (ties
            # "bytes" to the prob crossing). Clamp the target below the text box so the
            # arrow always points DOWN even when prob is already 1.0 at chunk 0 (Nitrogen).
            ax1.annotate(f"Bytes at first alert = {mbd3:.1f} KB",
                         xy=(first_alert, min(float(probs[first_alert]), 0.80)),
                         xytext=(tx, 0.93),
                         fontsize=9, ha="left", va="center",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                   edgecolor="gray", alpha=0.9),
                         arrowprops=dict(arrowstyle="->", color="black", lw=1.3))

    ax1.set_xlabel("Chunk index (100 events per chunk)", fontsize=11)
    ax1.set_ylabel("Stage 1 probability", fontsize=11, color="#0D47A1")
    ax2.set_ylabel("Cumulative WRITE bytes (KB, log)", fontsize=11, color="#BF360C")
    ax1.tick_params(axis="y", colors="#0D47A1")
    ax2.tick_params(axis="y", colors="#BF360C")
    ax1.set_ylim(-0.02, 1.02)
    # Start the x-axis slightly negative so a first-alert line at chunk 0 floats
    # clearly inside the plot instead of merging with the left y-axis spine.
    ax1.set_xlim(-0.015 * len(timeline), len(timeline))
    ax1.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

    # Title
    ax1.set_title(f"{fig_spec['label']}\n{fig_spec['subtitle']}",
                  fontsize=11.5, pad=10)

    # Opcode-mix annotation (top-left for FN, top-right for TP)
    is_fn = pid_data.get("max_prob", 0) < THRESHOLD
    if is_fn:
        ann_x, ann_y, ha = 0.97, 0.97, "right"
    else:
        ann_x, ann_y, ha = 0.97, 0.50, "right"
    opc_text = (f"Opcode mix (first 50 chunks):\n"
                f"  WRITE  {opc_pct.get('WRITE',0):.1f}%\n"
                f"  READ   {opc_pct.get('READ',0):.1f}%\n"
                f"  RENAME {opc_pct.get('RENAME',0):.1f}%")
    ax1.text(ann_x, ann_y, opc_text, transform=ax1.transAxes,
             fontsize=9, ha=ha, va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       edgecolor="gray", alpha=0.92))

    # Combined legend (both axes)
    lines = [p_line, w_line]
    labels = [l.get_label() for l in lines]
    # add threshold + alert (which are on ax1 axhline/axvline)
    handles, labs = ax1.get_legend_handles_labels()
    for h, lab in zip(handles, labs):
        if h not in lines:
            lines.append(h); labels.append(lab)
    ax1.legend(lines, labels, loc="lower right", fontsize=9, framealpha=0.93)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"figure_{fig_spec['id']}_{fig_spec['family'].lower()}_replay.png"
    svg = OUT_DIR / f"figure_{fig_spec['id']}_{fig_spec['family'].lower()}_replay.svg"
    fig.tight_layout()
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)

    print(f"[save] {png.name}")
    print(f"       max_prob={pid_data['max_prob']:.4f}, "
          f"first_alert_chunk={first_alert}, "
          f"MBD3={pid_data.get('mbd3_kb')}KB, "
          f"chunks_total={pid_data['n_chunks']}, plotted={len(timeline)}")


def main():
    for spec in FIGURES:
        if not spec["replay_json"].exists():
            print(f"[miss] {spec['id']}: {spec['replay_json']} not found")
            continue
        render(spec)


if __name__ == "__main__":
    main()
