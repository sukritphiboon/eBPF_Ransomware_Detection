"""Render Figure 4.7 -- bytes-to-detection (MBD3) per family + process-level CDF."""
from __future__ import annotations
import json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch

PROJECT    = Path(__file__).resolve().parent.parent
LOFO_DIR   = PROJECT / "ML_Pipeline" / "logs" / "lofo_merged"
REPLAY_DIR = PROJECT / "results" / "replay"
OUT_DIR    = PROJECT / "results" / "ch4_figures"
BAR_COLOR  = "#5B8DB8"
FAIL_COLOR = "#C0392B"
STUB_KB    = 5.0


def load_per_family_mbd3():
    rows = []
    for jf in sorted(LOFO_DIR.glob("*.json")):
        if jf.stem == "lofo_merged_logs": continue
        d = json.load(open(jf))
        fam  = d.get("family", jf.stem)
        mbd3 = d.get("metrics", {}).get("MBD3_KB")
        rows.append((fam, float(mbd3) if mbd3 is not None else float("inf")))
    return sorted(rows, key=lambda r: r[1])


def load_per_process_mbd3():
    per_fam = {}
    akira = []
    for jf in glob.glob(str(REPLAY_DIR / "Akira" / "RUN_*.json")):
        d = json.load(open(jf))
        for pd in d.get("pids", {}).values():
            m = pd.get("mbd3_kb")
            if m and m > 0: akira.append(float(m))
    if akira: per_fam["Akira"] = akira
    for fam, sub in [("BlackBasta","BlackBasta"),("Nitrogen","Nitrogen")]:
        vals = []
        for jf in glob.glob(str(REPLAY_DIR / sub / "RUN_*.json")):
            d = json.load(open(jf))
            for pd in d.get("pids", {}).values():
                m = pd.get("mbd3_kb")
                if m and m > 0: vals.append(float(m))
        if vals: per_fam[fam] = vals
    for fam in ["Bert","Sodinokibi"]:
        jf = LOFO_DIR / f"{fam}.json"
        if not jf.exists(): continue
        d   = json.load(open(jf))
        arr = d.get("per_process_mbd3_kb")
        if arr:
            vals = [float(x) for x in arr if x and x > 0]
            if vals: per_fam[fam] = vals
    return per_fam


def main():
    families_sorted = load_per_family_mbd3()
    per_proc        = load_per_process_mbd3()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(9.5, 5.8), dpi=179,
        gridspec_kw=dict(width_ratios=[1.2, 1.0]))

    # ── LEFT panel ─────────────────────────────────────────────────────────
    fams    = [f for f, _ in families_sorted]
    mbd3    = [m for _, m in families_sorted]
    max_fin = max(m for m in mbd3 if np.isfinite(m))

    for i, (f, m) in enumerate(families_sorted):
        if not np.isfinite(m):
            pass                               # SougoLock: no bar
        elif m == 0.0:
            axL.barh(i, STUB_KB, color=BAR_COLOR, edgecolor="black",
                     linewidth=0.6, height=0.7)
        else:
            axL.barh(i, m, color=BAR_COLOR, edgecolor="black",
                     linewidth=0.6, height=0.7)

    # Extend x-axis right so annotations (e.g. RAWorld 437 MB) are not clipped
    axL.set_xscale("log")
    axL.set_xlim(right=max_fin * 7)

    axL.set_yticks(range(len(fams)))
    axL.set_yticklabels(fams, fontsize=10)          # plain labels, no dagger in tick
    axL.set_xlabel(r"Per-family MBD3 (KB, $\log_{10}$ scale)", fontsize=10)
    axL.set_title("Per-family detection latency (MBD3)", fontsize=11, pad=6)
    axL.grid(True, axis="x", alpha=0.3, linestyle="--", linewidth=0.5)

    # Value annotations
    for i, (f, m) in enumerate(families_sorted):
        if not np.isfinite(m):
            continue                           # SougoLock explained in footnote
        elif m == 0.0:
            axL.text(STUB_KB * 1.6, i, "RENAME-triggered detection",
                     va="center", fontsize=9, clip_on=True)
        elif m >= 100_000:
            axL.text(m * 1.25, i, f"{m/1024:.0f} MB",
                     va="center", fontsize=9, clip_on=True)
        elif m >= 1000:
            axL.text(m * 1.25, i, f"{m/1024:.1f} MB",
                     va="center", fontsize=9, clip_on=True)
        else:
            axL.text(m * 1.25, i, f"{m:.1f} KB",
                     va="center", fontsize=9, clip_on=True)

    # Footnote below x-axis for SougoLock (paper-style: below the panel)
    axL.annotate(
        u"† SougoLock: No detection (MDR = 100%) — MBD3 is undefined.",
        xy=(0.0, -0.19), xycoords="axes fraction",
        fontsize=8.5, color=FAIL_COLOR, va="top")

    fail_line = mlines.Line2D([], [], color=FAIL_COLOR, marker="x",
                              linestyle="None", markersize=9, markeredgewidth=2,
                              label=u"† SougoLock: no detection")
    axL.legend(handles=[
        Patch(facecolor=BAR_COLOR, edgecolor="black", label="Detected (MBD3 defined)"),
        fail_line,
    ], loc="lower right", fontsize=9, framealpha=0.95)

    # ── RIGHT panel ────────────────────────────────────────────────────────
    fam_styles = {
        "Akira":      ("#E65100", "-",  2.0),
        "Bert":       ("#2E7D32", "-",  1.8),
        "Sodinokibi": ("#0288D1", "-",  1.8),
        "BlackBasta": ("#6A1B9A", "o",  10),
        "Nitrogen":   ("#AD1457", "s",  10),
    }

    axR.set_xscale("log")
    axR.set_xlim(0.05, 1e7)
    axR.set_ylim(-2, 102)
    axR.set_xlabel(r"Bytes overwritten before detection (KB, $\log_{10}$)", fontsize=10)
    axR.set_ylabel("Cumulative detections (%)", fontsize=10)
    axR.set_title("Process-level cumulative detection (MBD3)", fontsize=11, pad=6)
    axR.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    for fam, vals in per_proc.items():
        style = fam_styles.get(fam)
        if not style: continue
        color, marker, size = style
        vs = np.sort(vals)
        if len(vs) >= 5:
            y = np.arange(1, len(vs)+1) / len(vs) * 100
            axR.plot(vs, y, color=color, linestyle=marker, linewidth=size,
                     label=f"{fam}  (n={len(vals)})")
        else:
            for v in vs:
                axR.plot(v, 50, marker, color=color, markersize=size, alpha=0.85,
                         markeredgecolor="black", markeredgewidth=0.7)
            axR.plot([], [], marker, color=color, markersize=size,
                     label=f"{fam}  (n={len(vals)})")

    axR.axhline(y=75, color="gray", linestyle=":", linewidth=1,
                label="P75 (= MBD3 definition)")
    axR.legend(loc="lower right", fontsize=9, framealpha=0.95,
               title="Family (process count)")

    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.17, top=0.92, wspace=0.38)

    png = OUT_DIR / "figure_4_7_bytes_to_detection.png"
    svg = OUT_DIR / "figure_4_7_bytes_to_detection.svg"
    fig.savefig(png, dpi=179)
    fig.savefig(svg)
    plt.close(fig)
    print(f"[save] {png}  {png.stat().st_size//1024} KB")


if __name__ == "__main__":
    main()
