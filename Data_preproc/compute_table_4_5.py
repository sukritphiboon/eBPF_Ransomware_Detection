"""Compute Table 4.5 per-family stats for thesis Chapter 4.

Columns:
  - Family
  - Group (G1 Encryption / G2 Rename / G3 Bimodal)
  - Runs
  - WRITE:RENAME ratio (count of WRITE events : count of RENAME events)
  - WaR rate (%) — fraction of WRITE events that overlap latest READ
  - RaR rate (%) — fraction of READ events that overlap latest READ
  - Bytes/run (median) — median total WRITE bytes per run

Output:
  results/table_4_5_behavioural_clusters.{csv,md,tex}
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

DATASET = Path("dataset_final_for_ai")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

# Group assignment confirmed by user 2026-04-27
GROUPS = {
    "Bert":       "G1 Encryption",
    "BlackBasta": "G1 Encryption",
    "HelloKitty": "G1 Encryption",
    "IceFire":    "G1 Encryption",
    "Nitrogen":   "G1 Encryption",
    "Sodinokibi": "G1 Encryption",
    "SougoLock":  "G1 Encryption",
    "Guunra":     "G2 Rename",
    "Akira":      "G3 Bimodal",
    "Lockbit":    "G3 Mixed",
    "Monti":      "G3 Mixed",
    "RAWorld":    "G3 Mixed",
    "RansomEXX":  "G3 Mixed",
    "Royal":      "G3 Mixed",
}
FAMILY_ORDER = list(GROUPS.keys())

# Sensor opcodes
WRITE = 1
READ  = 2
RENAME = 5


def per_run_stats(run_dir: Path):
    """Return dict with per-run aggregates (or None if no parquet)."""
    pq = run_dir / "recording_filtered.parquet"
    if not pq.exists():
        pq = run_dir / "recording.parquet"
    if not pq.exists():
        return None

    cols_needed = ["OpCode", "Label", "Size (Bytes)"]
    # WaR/RaR optional — file might lack precomputed columns
    try:
        # Probe
        head = pd.read_parquet(pq, columns=["WaR_overlap"]).head(0)
        has_war = True
    except Exception:
        has_war = False

    if has_war:
        cols_needed += ["WaR_overlap", "RaR_overlap"]

    df = pd.read_parquet(pq, columns=cols_needed)
    mw = df[df["Label"] == 1]
    if mw.empty:
        return {
            "writes": 0, "reads": 0, "renames": 0,
            "war_on_writes": 0, "rar_on_reads": 0,
            "write_bytes": 0,
            "has_war": has_war,
        }

    writes_mask = mw["OpCode"] == WRITE
    reads_mask = mw["OpCode"] == READ
    renames_mask = mw["OpCode"] == RENAME

    out = {
        "writes": int(writes_mask.sum()),
        "reads": int(reads_mask.sum()),
        "renames": int(renames_mask.sum()),
        "write_bytes": int(mw.loc[writes_mask, "Size (Bytes)"].fillna(0).sum()),
        "has_war": has_war,
    }

    if has_war:
        out["war_on_writes"] = int(mw.loc[writes_mask, "WaR_overlap"].astype("int8").sum())
        out["rar_on_reads"]  = int(mw.loc[reads_mask, "RaR_overlap"].astype("int8").sum())
    else:
        out["war_on_writes"] = None
        out["rar_on_reads"] = None

    return out


def main():
    rows = []
    for fam in FAMILY_ORDER:
        fam_dir = DATASET / fam
        if not fam_dir.is_dir():
            print(f"[SKIP] {fam}: no dir")
            continue

        per_run = []
        n_with_war = 0
        for run in sorted(fam_dir.iterdir()):
            if not run.is_dir():
                continue
            s = per_run_stats(run)
            if s is None:
                continue
            per_run.append(s)
            if s["has_war"]:
                n_with_war += 1

        if not per_run:
            continue

        n_runs = len(per_run)
        total_writes  = sum(r["writes"] for r in per_run)
        total_reads   = sum(r["reads"] for r in per_run)
        total_renames = sum(r["renames"] for r in per_run)
        total_bytes_per_run = [r["write_bytes"] for r in per_run]

        # WRITE:RENAME ratio (writes vs renames)
        if total_renames == 0:
            wr_ratio_str = f"{total_writes:,}:0"   # express as raw with rename=0
        else:
            wr_ratio = total_writes / total_renames
            wr_ratio_str = f"{wr_ratio:,.1f}:1"

        # WaR / RaR — only over runs with precomputed overlap
        runs_with = [r for r in per_run if r["has_war"]]
        if runs_with:
            sum_war = sum(r["war_on_writes"] for r in runs_with)
            sum_rar = sum(r["rar_on_reads"] for r in runs_with)
            sum_w   = sum(r["writes"] for r in runs_with)
            sum_r   = sum(r["reads"] for r in runs_with)
            war_pct = (sum_war / sum_w * 100) if sum_w else 0.0
            rar_pct = (sum_rar / sum_r * 100) if sum_r else 0.0
        else:
            war_pct = None
            rar_pct = None

        # Median bytes per run
        bytes_median = int(pd.Series(total_bytes_per_run).median()) if total_bytes_per_run else 0

        rows.append({
            "Family": fam,
            "Group": GROUPS[fam],
            "Runs": n_runs,
            "Writes": total_writes,
            "Reads": total_reads,
            "Renames": total_renames,
            "WRITE:RENAME": wr_ratio_str,
            "WaR_rate_pct": round(war_pct, 2) if war_pct is not None else None,
            "RaR_rate_pct": round(rar_pct, 2) if rar_pct is not None else None,
            "war_coverage_runs": n_with_war,
            "bytes_per_run_median": bytes_median,
        })

    df = pd.DataFrame(rows)

    def human_bytes(n):
        if n == 0: return "0"
        for unit, div in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)]:
            if n >= div:
                return f"{n/div:,.2f} {unit}"
        return f"{n:,} B"

    df["bytes_per_run_human"] = df["bytes_per_run_median"].apply(human_bytes)
    print(df[["Family", "Group", "Runs", "WRITE:RENAME",
              "WaR_rate_pct", "RaR_rate_pct", "bytes_per_run_human"]].to_string(index=False))

    # Save CSV + JSON
    df.to_csv(OUT_DIR / "table_4_5_behavioural_clusters.csv", index=False)
    df.to_json(OUT_DIR / "table_4_5_behavioural_clusters.json",
               orient="records", indent=2)

    # ---- LaTeX output ----
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Behavioural clusters by WRITE:RENAME ratio and WaR frequency.}")
    lines.append(r"\label{tab:behavioural_clusters}")
    lines.append(r"\begin{tabular}{llrlrrr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Family} & \textbf{Group} & \textbf{Runs}"
                 r" & \textbf{W:R} & \textbf{WaR (\%)} & \textbf{RaR (\%)}"
                 r" & \textbf{Bytes/run (median)} \\")
    lines.append(r"\midrule")

    # Sort by Group then Family for clarity
    df_sorted = df.sort_values(["Group", "Family"]).reset_index(drop=True)
    last_group = None
    for _, r in df_sorted.iterrows():
        # group separator
        if r["Group"] != last_group:
            if last_group is not None:
                lines.append(r"\midrule")
            last_group = r["Group"]
        war = f"{r['WaR_rate_pct']:.2f}" if r["WaR_rate_pct"] is not None else "N/A"
        rar = f"{r['RaR_rate_pct']:.2f}" if r["RaR_rate_pct"] is not None else "N/A"
        # Replace colon with thin-space colon and "0" denominator with infinity
        wr_str = r["WRITE:RENAME"]
        if wr_str.endswith(":0"):
            wr = r"$\infty$\,(no rename)"
        else:
            wr = "$" + wr_str.replace(":", r"\,:\,") + "$"
        bpr = human_bytes(r["bytes_per_run_median"])
        lines.append(f"{r['Family']} & {r['Group']} & {r['Runs']} & {wr} & {war} & {rar} & {bpr} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex = "\n".join(lines)
    (OUT_DIR / "table_4_5_behavioural_clusters.tex").write_text(tex, encoding="utf-8")

    # Markdown
    md_lines = ["| Family | Group | Runs | W:R | WaR (%) | RaR (%) | Bytes/run (median) |",
                "|---|---|---:|---|---:|---:|---:|"]
    for _, r in df_sorted.iterrows():
        war = f"{r['WaR_rate_pct']:.2f}" if r["WaR_rate_pct"] is not None else "N/A"
        rar = f"{r['RaR_rate_pct']:.2f}" if r["RaR_rate_pct"] is not None else "N/A"
        wr_str = r["WRITE:RENAME"]
        wr_md = "∞ (no rename)" if wr_str.endswith(":0") else wr_str
        bpr = human_bytes(r["bytes_per_run_median"])
        md_lines.append(f"| {r['Family']} | {r['Group']} | {r['Runs']} | "
                        f"{wr_md} | {war} | {rar} | {bpr} |")
    (OUT_DIR / "table_4_5_behavioural_clusters.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved:")
    print(f"  {OUT_DIR / 'table_4_5_behavioural_clusters.csv'}")
    print(f"  {OUT_DIR / 'table_4_5_behavioural_clusters.json'}")
    print(f"  {OUT_DIR / 'table_4_5_behavioural_clusters.tex'}")
    print(f"  {OUT_DIR / 'table_4_5_behavioural_clusters.md'}")


if __name__ == "__main__":
    main()
