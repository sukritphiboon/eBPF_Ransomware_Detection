"""Render DATASET_SUMMARY_*.json into thesis-style outputs:
  - HTML report (neutral styling, no colour gradients, no quarantine column)
  - 4 separate grayscale PNG charts (for direct insertion into thesis)

Usage:
    python Data_preproc/render_dataset_summary.py \\
        --json D:/DataDrive/dataset_merged_v290v478/DATASET_SUMMARY_MERGED.json
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np


# Thesis-style matplotlib defaults: serif font, grayscale palette
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "axes.grid": False,
})


HTML_CSS = """
body { font-family: 'Times New Roman', Georgia, serif; margin: 20px;
       background: white; color: #000; font-size: 11pt; }
.container { max-width: 1200px; margin: auto; padding: 20px;
             border: 1px solid #333; }
h1 { text-align: center; font-size: 18pt; font-weight: bold; margin: 10px 0; }
h3 { font-size: 13pt; border-bottom: 1px solid #333; padding-bottom: 3px;
     margin-top: 20px; }
.meta { text-align: center; color: #333; margin-bottom: 20px; font-size: 10pt; }
.stats { display: flex; gap: 10px; justify-content: center; margin: 20px 0;
         flex-wrap: wrap; }
.card { padding: 15px 25px; background: white; color: black;
        border: 1.5px solid #000; text-align: center; min-width: 140px; }
.card h2 { margin: 0; font-size: 18pt; font-weight: bold; }
.card p  { margin: 5px 0 0; font-size: 9pt; }
table { width: 100%; border-collapse: collapse; margin-top: 15px; font-size: 10pt; }
th, td { padding: 6px 10px; border: 1px solid #000; text-align: left;
         vertical-align: top; }
th { background: #e6e6e6; font-weight: bold; }
tr:nth-child(even) td { background: #f7f7f7; }
code { background: #f0f0f0; padding: 1px 4px; font-family: 'Consolas', monospace;
       font-size: 9pt; }
.hashlist { font-family: 'Consolas', monospace; font-size: 9pt; }
"""


def _html(summary: dict) -> str:
    totals = summary["totals"]
    benign = summary["benign"]
    families = summary["families"]

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    fam_list = sorted(families.keys())
    for fam in fam_list:
        s = families[fam]
        if s["runs"] == 0:
            continue
        sets_text = ", ".join(s["sets_covered"]) if s["sets_covered"] else "-"
        coverage_text = "Complete" if s["coverage_complete"] else (
            "Missing: " + ", ".join(s["missing_sets"]) if s["missing_sets"]
            else "Partial")
        hash_html = "<br>".join(s["hashes"])
        rows.append(
            f"<tr>"
            f"<td><b>{fam}</b></td>"
            f"<td>{s['runs']}</td>"
            f"<td>{s['unique_hashes']}</td>"
            f"<td>{sets_text}</td>"
            f"<td>{s['total_mw_events']:,}</td>"
            f"<td>{s['rw_only']}</td>"
            f"<td>{s['mixed']}</td>"
            f"<td class='hashlist'>{hash_html}</td>"
            f"<td>{coverage_text}</td>"
            f"</tr>"
        )

    body = f"""
<div class='container'>
<h1>Dataset Summary (v290 + v478 merged)</h1>
<p class='meta'>Generated: {ts}<br>Root: <code>{summary['dataset_root']}</code></p>

<div class='stats'>
<div class='card'><h2>{totals['families']}</h2><p>Families</p></div>
<div class='card'><h2>{totals['total_runs']:,}</h2><p>Total runs</p></div>
<div class='card'><h2>{totals['unique_hashes_across_families']}</h2>
    <p>Unique hashes</p></div>
<div class='card'><h2>{totals['total_mw_events']:,}</h2>
    <p>Malware events</p></div>
<div class='card'><h2>{benign['parquets']}</h2>
    <p>Benign parquets</p></div>
</div>

<h3>Per-family breakdown</h3>
<table>
<tr>
<th>Family</th><th>Runs</th><th>Hashes</th><th>Sets covered</th>
<th>MW events</th><th>RW only</th><th>Mixed</th>
<th>Hash IDs</th><th>Coverage</th>
</tr>
{''.join(rows)}
</table>

<h3>Hash run-count per family</h3>
<table>
<tr><th>Family</th><th>Hash</th><th># runs</th></tr>
"""
    hash_rows = []
    for fam in fam_list:
        s = families[fam]
        for h, cnt in sorted(s.get("hash_run_counts", {}).items(),
                             key=lambda kv: -kv[1]):
            hash_rows.append(
                f"<tr><td>{fam}</td><td><code>{h}</code></td><td>{cnt}</td></tr>"
            )
    body += "".join(hash_rows)
    body += "</table>"

    body += f"""
<h3>Benign pool</h3>
<table>
<tr><th>Parquets</th><th>Total size (MB)</th></tr>
<tr><td>{benign['parquets']}</td>
    <td>{benign.get('total_mb', '-')}</td></tr>
</table>
</div>
"""

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Dataset Summary</title><style>{HTML_CSS}</style>"
        f"</head><body>{body}</body></html>"
    )


def _render_runs_chart(families: dict, fam_list: list, out_path: Path) -> None:
    runs = [families[f]["runs"] for f in fam_list]
    rw = [families[f]["rw_only"] for f in fam_list]
    mx = [families[f]["mixed"] for f in fam_list]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(fam_list))
    ax.bar(x, rw, label="RW only", color="white", edgecolor="black",
           hatch="////", linewidth=0.8)
    ax.bar(x, mx, bottom=rw, label="Mixed", color="black",
           edgecolor="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(fam_list, rotation=45, ha="right")
    ax.set_ylabel("Number of runs")
    ax.set_title("Runs per ransomware family (stacked by mode)")
    ax.legend(loc="upper right", frameon=True, edgecolor="black")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", color="gray", linewidth=0.5)
    for i, v in enumerate(runs):
        ax.text(x[i], v + 1, str(v), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_events_chart(families: dict, fam_list: list, out_path: Path) -> None:
    mw = [families[f]["total_mw_events"] / 1e6 for f in fam_list]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(fam_list))
    bars = ax.bar(x, mw, color="white", edgecolor="black", linewidth=0.8,
                  hatch="")
    ax.set_xticks(x)
    ax.set_xticklabels(fam_list, rotation=45, ha="right")
    ax.set_ylabel("Malware events (millions, log scale)")
    ax.set_title("Malware events per family")
    ax.set_yscale("log")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", color="gray", linewidth=0.5,
                  which="both")
    for b, v in zip(bars, mw):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}M",
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_hashes_chart(families: dict, fam_list: list, out_path: Path) -> None:
    hashes = [families[f]["unique_hashes"] for f in fam_list]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(fam_list))
    bars = ax.bar(x, hashes, color="white", edgecolor="black",
                  linewidth=0.8, hatch="..")
    ax.set_xticks(x)
    ax.set_xticklabels(fam_list, rotation=45, ha="right")
    ax.set_ylabel("Unique binary hashes")
    ax.set_title("Hash diversity per family")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", color="gray", linewidth=0.5)
    for b, v in zip(bars, hashes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, str(v),
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_balance_chart(families: dict, fam_list: list, out_path: Path) -> None:
    rw = [families[f]["rw_only"] for f in fam_list]
    mx = [families[f]["mixed"] for f in fam_list]
    ratio = [m / max(r, 1) for r, m in zip(rw, mx)]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(fam_list))
    ax.bar(x, ratio, color="white", edgecolor="black",
           linewidth=0.8, hatch="\\\\\\\\")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8,
               label="RW = Mixed (parity)")
    ax.set_xticks(x)
    ax.set_xticklabels(fam_list, rotation=45, ha="right")
    ax.set_ylabel("Mixed / RW ratio")
    ax.set_title("RW vs Mixed collection balance per family")
    ax.legend(loc="upper right", frameon=True, edgecolor="black")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", color="gray", linewidth=0.5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--out-html", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Directory for individual PNG charts "
                         "(defaults to directory of --json)")
    args = ap.parse_args()

    if not args.json.exists():
        print(f"[err] not found: {args.json}")
        return 2
    summary = json.loads(args.json.read_text(encoding="utf-8"))
    if args.out_html is None:
        args.out_html = args.json.with_suffix(".html")
    out_dir = args.out_dir or args.json.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write HTML
    args.out_html.write_text(_html(summary), encoding="utf-8")
    print(f"[done] HTML: {args.out_html}")

    # Write four separate PNGs
    families = summary["families"]
    fam_list = [f for f in sorted(families.keys())
                if families[f]["runs"] > 0]

    charts = [
        ("dataset_runs_per_family.png", _render_runs_chart),
        ("dataset_mw_events_per_family.png", _render_events_chart),
        ("dataset_hash_diversity.png", _render_hashes_chart),
        ("dataset_rw_mixed_balance.png", _render_balance_chart),
    ]
    for fname, fn in charts:
        out_path = out_dir / fname
        fn(families, fam_list, out_path)
        print(f"[done] PNG:  {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
