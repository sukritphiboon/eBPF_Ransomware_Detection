# analyze_new_runs.py
# Analyze opcode distribution and process-level stats for new malware collection runs
# [START] 2026-03-25 -- new runs from Orchestrator_rw/dataset_malware_collection/

import os
import sys
import glob
import json
import pandas as pd
import numpy as np

# [DIR] paths
NEW_RUNS_DIR = r"D:\MyProject\Orchestrator_rw\dataset_malware_collection"

# Sensor opcode mapping (sensor_full.py ground truth)
OPCODE_NAMES = {0: "UNKNOWN", 1: "WRITE", 2: "READ", 3: "OPEN_legacy",
                4: "CLOSE_legacy", 5: "RENAME", 6: "DELETE_legacy"}

# ---- helpers ----------------------------------------------------------------

def load_parquet_safe(path):
    """Load parquet, return None on error."""
    try:
        return pd.read_parquet(path)
    except Exception as e:
        print(f"  [WARN] Cannot read {os.path.basename(path)}: {e}", file=sys.stderr)
        return None


def parse_run_meta(run_dir):
    """Extract family, set, and run_type from directory name."""
    name = os.path.basename(run_dir)
    parts = name.split("_")
    if parts[1] == "MIXED":
        return parts[2], parts[3], "MIXED"
    else:
        return parts[1], parts[2], "RansomOnly"


def normalize_cols(df):
    """Normalize column names to lowercase snake_case used by analysis code."""
    rename_map = {
        "Timestamp":      "timestamp",
        "Process ID":     "pid",
        "Process Name":   "process_name",
        "OpCode":         "opcode",
        "Path Name":      "path",
        "Offset (Bytes)": "offset",
        "Size (Bytes)":   "size",
        "Label":          "label",
        "WaR":            "war",
        "RaR":            "rar",
        "RaW":            "raw",
        "WaW":            "waw",
        # lowercase variants (old dataset schema)
        "timestamp":      "timestamp",
        "pid":            "pid",
        "opcode":         "opcode",
        "path":           "path",
        "offset":         "offset",
        "size":           "size",
        "label":          "label",
    }
    df = df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map})
    return df


def compute_process_stats(df, family, run_type):
    """
    Per-process stats for a single run's dataframe.
    Returns list of dicts (one per malware process).
    """
    records = []
    if "label" not in df.columns:
        return records
    mal_df = df[df["label"] == 1]
    if mal_df.empty:
        return records

    for pid, grp in mal_df.groupby("pid"):
        n = len(grp)
        write_mask  = grp["opcode"] == 1
        read_mask   = grp["opcode"] == 2
        rename_mask = grp["opcode"] == 5

        n_write  = int(write_mask.sum())
        n_read   = int(read_mask.sum())
        n_rename = int(rename_mask.sum())

        total_bytes_written = grp.loc[write_mask, "size"].sum() if n_write > 0 else 0

        # elapsed time (seconds) — Timestamp is float seconds in new schema
        ts = grp["timestamp"].sort_values()
        if len(ts) > 1:
            # detect unit: if max > 1e9 assume nanoseconds, else seconds
            elapsed = float(ts.iloc[-1] - ts.iloc[0])
            if elapsed > 1e9:
                elapsed /= 1e9  # convert ns to s
        else:
            elapsed = 0.0

        write_velocity = n_write / elapsed if elapsed > 1.0 else float("nan")

        # write size distribution
        ws = grp.loc[write_mask, "size"] if n_write > 0 else pd.Series([], dtype=float)
        write_size_median = float(ws.median()) if len(ws) > 0 else 0.0
        write_size_max    = float(ws.max())    if len(ws) > 0 else 0.0

        # WaR/WaW (new schema has precomputed columns)
        war_events = int((grp["war"] > 0).sum()) if "war" in grp.columns else 0
        waw_events = int((grp["waw"] > 0).sum()) if "waw" in grp.columns else 0

        # unique paths
        n_paths = int(grp["path"].nunique()) if "path" in grp.columns else 0

        records.append({
            "family":              family,
            "run_type":            run_type,
            "pid":                 pid,
            "n_events":            n,
            "n_write":             n_write,
            "n_read":              n_read,
            "n_rename":            n_rename,
            "write_ratio":         n_write / n if n > 0 else 0,
            "read_ratio":          n_read  / n if n > 0 else 0,
            "rename_ratio":        n_rename / n if n > 0 else 0,
            "total_bytes_written": float(total_bytes_written),
            "elapsed_sec":         elapsed,
            "write_velocity":      write_velocity,
            "write_size_median":   write_size_median,
            "write_size_max":      write_size_max,
            "unique_paths":        n_paths,
            "war_events":          war_events,
            "waw_events":          waw_events,
        })
    return records


# ---- main -------------------------------------------------------------------

def main():
    run_dirs = sorted(glob.glob(os.path.join(NEW_RUNS_DIR, "RUN_*")))
    print(f"[START] Found {len(run_dirs)} run directories\n")

    # Aggregate containers
    opcode_counts = {}   # family -> {opcode: total_count}
    process_rows  = []
    run_summary   = []

    for run_dir in run_dirs:
        family, set_id, run_type = parse_run_meta(run_dir)
        parquets = glob.glob(os.path.join(run_dir, "*.parquet"))
        parquets = [p for p in parquets if "biosnoop" not in os.path.basename(p)]

        if not parquets:
            print(f"  [WARN] No parquet in {os.path.basename(run_dir)}")
            continue

        run_frames = []
        for pq in parquets:
            df = load_parquet_safe(pq)
            if df is not None:
                df = normalize_cols(df)
                run_frames.append(df)

        if not run_frames:
            continue

        full_df = pd.concat(run_frames, ignore_index=True)

        # --- opcode distribution for this run (malware events only) ---
        if "label" in full_df.columns:
            mal_df  = full_df[full_df["label"] == 1]
        else:
            mal_df  = full_df
        opc_cnt = mal_df["opcode"].value_counts().to_dict() if "opcode" in full_df.columns else {}

        if family not in opcode_counts:
            opcode_counts[family] = {}
        for opc, cnt in opc_cnt.items():
            opcode_counts[family][opc] = opcode_counts[family].get(opc, 0) + cnt

        # --- process-level stats ---
        proc_stats = compute_process_stats(full_df, family, run_type)
        process_rows.extend(proc_stats)

        # --- run-level summary ---
        n_total = len(full_df)
        n_mal   = int((full_df["label"] == 1).sum()) if "label" in full_df.columns else 0
        n_ben   = n_total - n_mal
        mal_pct = 100.0 * n_mal / n_total if n_total > 0 else 0
        if "label" in full_df.columns and "opcode" in full_df.columns and "size" in full_df.columns:
            mal_write_bytes = full_df.loc[(full_df["label"] == 1) & (full_df["opcode"] == 1), "size"].sum()
        else:
            mal_write_bytes = 0

        run_summary.append({
            "run":           os.path.basename(run_dir),
            "family":        family,
            "set":           set_id,
            "run_type":      run_type,
            "n_total":       n_total,
            "n_mal":         n_mal,
            "n_ben":         n_ben,
            "mal_pct":       round(mal_pct, 1),
            "mal_GB_written": round(mal_write_bytes / 1e9, 2),
        })

    # =========================================================================
    # [LOG] REPORT
    # =========================================================================

    print("=" * 70)
    print("1. RUN SUMMARY")
    print("=" * 70)
    summary_df = pd.DataFrame(run_summary)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.2f}".format)
    print(summary_df.to_string(index=False))

    print()
    print("=" * 70)
    print("2. OPCODE DISTRIBUTION (malware events only)")
    print("=" * 70)
    for family in sorted(opcode_counts.keys()):
        counts = opcode_counts[family]
        total  = sum(counts.values())
        print(f"\n  [{family}]  (total malware events: {total:,})")
        for opc in sorted(counts.keys()):
            name = OPCODE_NAMES.get(int(opc), f"opc_{opc}")
            pct  = 100.0 * counts[opc] / total if total > 0 else 0
            print(f"    opcode={opc} ({name:15s}): {counts[opc]:>12,}  ({pct:5.1f}%)")

    print()
    print("=" * 70)
    print("3. PROCESS-LEVEL STATS (malware processes)")
    print("=" * 70)
    proc_df = pd.DataFrame(process_rows)
    if proc_df.empty:
        print("  [WARN] No process records found (check label column)")
    else:
        grp_stats = proc_df.groupby("family").agg(
            n_procs          = ("pid",                "count"),
            n_events_median  = ("n_events",           "median"),
            n_events_p90     = ("n_events",           lambda x: x.quantile(0.9)),
            write_ratio_mean = ("write_ratio",        "mean"),
            read_ratio_mean  = ("read_ratio",         "mean"),
            rename_ratio_mean= ("rename_ratio",       "mean"),
            write_vel_median = ("write_velocity",     "median"),
            write_size_med_B = ("write_size_median",  "median"),
            GB_written_total = ("total_bytes_written","sum"),
            unique_paths_med = ("unique_paths",       "median"),
            war_nonzero_runs = ("war_events",         lambda x: (x > 0).sum()),
            waw_nonzero_runs = ("waw_events",         lambda x: (x > 0).sum()),
        ).reset_index()
        grp_stats["GB_written_total"] = grp_stats["GB_written_total"] / 1e9
        print(grp_stats.to_string(index=False))

        print()
        print("-- Per-family write size P-tiles (bytes, malware procs only) --")
        for fam, sub in proc_df.groupby("family"):
            sizes = sub["write_size_median"].dropna()
            if sizes.empty:
                continue
            print(f"  {fam:15s}: "
                  f"P25={sizes.quantile(0.25):>10,.0f}  "
                  f"P50={sizes.quantile(0.50):>10,.0f}  "
                  f"P75={sizes.quantile(0.75):>10,.0f}  "
                  f"max={sizes.max():>10,.0f}")

    print()
    print("=" * 70)
    print("4. FAMILY COUNTS (runs vs target=15)")
    print("=" * 70)
    if not summary_df.empty:
        fam_cnt = summary_df.groupby(["family", "run_type"]).size().reset_index(name="runs")
        print(fam_cnt.to_string(index=False))

    print("\n[OK] Analysis complete.")


if __name__ == "__main__":
    main()
