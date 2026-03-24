"""
analyze_akira_fn.py -- Investigate Akira MDR=20.83% (14 TP, 10 FN)

Loads all Akira recording.parquet files, profiles every malware process,
and identifies FN candidates (short duration, low event count).

No model inference -- uses event count / behavioral features as proxy.
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
AKIRA_DIR = Path(r"D:\MyProject\dataset_final_for_ai\Akira")
MIN_EVENTS = 10  # model skips processes below this threshold

# ---------------------------------------------------------------------------
# 1. Load all Akira recording.parquet files
# ---------------------------------------------------------------------------
print("=" * 80)
print("[INFO] Loading Akira recording.parquet files ...")
print("=" * 80)

COLS = ["Timestamp", "Process ID", "OpCode", "Size (Bytes)",
        "Offset (Bytes)", "Label"]

frames = []
run_dirs = sorted([d for d in AKIRA_DIR.iterdir() if d.is_dir()])
for rd in run_dirs:
    pq = rd / "recording.parquet"
    if pq.exists():
        df = pd.read_parquet(pq, columns=COLS)
        df["run"] = rd.name
        frames.append(df)
        print(f"  [OK] {rd.name}: {len(df):>10,} events")
    else:
        print(f"  [WARN] {rd.name}: no recording.parquet found")

all_df = pd.concat(frames, ignore_index=True)
print(f"\n[INFO] Total events loaded: {len(all_df):,}")
print(f"[INFO] Total runs: {len(frames)}")

# ---------------------------------------------------------------------------
# 2. Filter to malware processes (Label > 0)
# ---------------------------------------------------------------------------
mal_df = all_df[all_df["Label"] > 0].copy()
print(f"\n[INFO] Malware events: {len(mal_df):,}")
total_mal_procs = mal_df.groupby(["run", "Process ID"]).ngroups
print(f"[INFO] Unique malware (run, PID) pairs: {total_mal_procs}")

# ---------------------------------------------------------------------------
# 3. Per-process profiling
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] Per-process profiling (malware only)")
print("=" * 80)

grouped = mal_df.groupby(["run", "Process ID"])

profiles = []
for (run, pid), g in grouped:
    ts = g["Timestamp"]
    sz = g["Size (Bytes)"]
    oc = g["OpCode"]
    writes = g[oc == 1]
    reads  = g[oc == 2]
    renames = g[oc == 5]

    profile = {
        "run": run,
        "pid": pid,
        "event_count": len(g),
        "duration_s": ts.max() - ts.min(),
        "write_count": len(writes),
        "read_count": len(reads),
        "rename_count": len(renames),
        "mean_write_size": writes["Size (Bytes)"].mean() if len(writes) > 0 else 0.0,
        "median_write_size": writes["Size (Bytes)"].median() if len(writes) > 0 else 0.0,
        "total_bytes_written": writes["Size (Bytes)"].sum() if len(writes) > 0 else 0,
        "write_ratio": len(writes) / len(g) if len(g) > 0 else 0.0,
        "rename_ratio": len(renames) / len(g) if len(g) > 0 else 0.0,
    }
    profiles.append(profile)

prof_df = pd.DataFrame(profiles)

# Mark which processes would be skipped by MIN_EVENTS
prof_df["skipped"] = prof_df["event_count"] < MIN_EVENTS

# ---------------------------------------------------------------------------
# 4. Summary statistics
# ---------------------------------------------------------------------------
print(f"\n[INFO] Total malware processes: {len(prof_df)}")
print(f"[INFO] Skipped (event_count < {MIN_EVENTS}): {prof_df['skipped'].sum()}")
print(f"[INFO] Eligible (event_count >= {MIN_EVENTS}): {(~prof_df['skipped']).sum()}")

eligible = prof_df[~prof_df["skipped"]]

print(f"\n--- Eligible malware process statistics ---")
for col in ["event_count", "duration_s", "write_count", "read_count",
            "rename_count", "mean_write_size", "median_write_size",
            "total_bytes_written", "write_ratio", "rename_ratio"]:
    vals = eligible[col]
    print(f"  {col:>22s}:  mean={vals.mean():>12.2f}  "
          f"median={vals.median():>12.2f}  "
          f"min={vals.min():>12.2f}  max={vals.max():>12.2f}  "
          f"std={vals.std():>12.2f}")

# ---------------------------------------------------------------------------
# 5. Event count distribution (all malware procs, including skipped)
# ---------------------------------------------------------------------------
print(f"\n--- Event count distribution (all {len(prof_df)} malware processes) ---")
bins = [0, MIN_EVENTS, 50, 100, 500, 1000, float("inf")]
labels_list = [f"< {MIN_EVENTS} (skipped)", f"{MIN_EVENTS}-49", "50-99",
               "100-499", "500-999", ">= 1000"]
prof_df["event_bin"] = pd.cut(prof_df["event_count"], bins=bins,
                               labels=labels_list, right=False)
dist = prof_df["event_bin"].value_counts().sort_index()
for label, count in dist.items():
    pct = 100.0 * count / len(prof_df)
    print(f"  {label:>20s}: {count:>4d}  ({pct:5.1f}%)")

# ---------------------------------------------------------------------------
# 6. FN candidate analysis -- all eligible procs sorted by event_count
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] FN candidate analysis (eligible processes sorted by event_count ASC)")
print("[INFO] LOFO result: 14 TP, 10 FN => 24 eligible. Bottom-N by event count")
print("[INFO] are likely FN candidates (fewer events = less signal for the model).")
print("=" * 80)

eligible_sorted = eligible.sort_values("event_count").reset_index(drop=True)

print(f"\n{'#':>3}  {'Run':>35s}  {'PID':>7s}  {'Events':>8s}  {'Dur(s)':>8s}  "
      f"{'Writes':>7s}  {'Reads':>7s}  {'Renames':>7s}  "
      f"{'MeanWrSz':>10s}  {'MedWrSz':>10s}  {'TotWrMB':>9s}  "
      f"{'WrRatio':>7s}  {'RenRatio':>8s}")
print("-" * 155)

for i, row in eligible_sorted.iterrows():
    tot_wr_mb = row["total_bytes_written"] / (1024 * 1024)
    print(f"{i+1:>3d}  {row['run']:>35s}  {int(row['pid']):>7d}  "
          f"{int(row['event_count']):>8d}  {row['duration_s']:>8.2f}  "
          f"{int(row['write_count']):>7d}  {int(row['read_count']):>7d}  "
          f"{int(row['rename_count']):>7d}  "
          f"{row['mean_write_size']:>10.1f}  {row['median_write_size']:>10.1f}  "
          f"{tot_wr_mb:>9.2f}  "
          f"{row['write_ratio']:>7.3f}  {row['rename_ratio']:>8.4f}")

# ---------------------------------------------------------------------------
# 7. Per-run aggregation
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] Per-run malware process summary")
print("=" * 80)

run_summary = eligible.groupby("run").agg(
    n_procs=("pid", "count"),
    total_events=("event_count", "sum"),
    mean_events=("event_count", "mean"),
    min_events=("event_count", "min"),
    max_events=("event_count", "max"),
    total_writes=("write_count", "sum"),
    total_renames=("rename_count", "sum"),
).sort_values("mean_events")

print(f"\n{'Run':>35s}  {'#Procs':>6s}  {'TotEvts':>9s}  {'MeanEvts':>9s}  "
      f"{'MinEvts':>8s}  {'MaxEvts':>8s}  {'TotWrites':>9s}  {'TotRenames':>10s}")
print("-" * 110)
for run, row in run_summary.iterrows():
    print(f"{run:>35s}  {int(row['n_procs']):>6d}  {int(row['total_events']):>9d}  "
          f"{row['mean_events']:>9.1f}  {int(row['min_events']):>8d}  "
          f"{int(row['max_events']):>8d}  {int(row['total_writes']):>9d}  "
          f"{int(row['total_renames']):>10d}")

# ---------------------------------------------------------------------------
# 8. Bottom-10 vs Top-14 comparison (proxy for FN vs TP)
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] Bottom-10 vs Top-14 comparison (proxy for FN vs TP)")
print("[INFO] Assumption: model is more likely to miss processes with fewer events")
print("=" * 80)

n_eligible = len(eligible_sorted)
if n_eligible >= 24:
    bottom10 = eligible_sorted.head(10)
    top14 = eligible_sorted.tail(14)
else:
    # If fewer than 24 eligible, split proportionally
    n_fn = min(10, n_eligible)
    bottom10 = eligible_sorted.head(n_fn)
    top14 = eligible_sorted.tail(n_eligible - n_fn)
    print(f"[WARN] Only {n_eligible} eligible processes (expected 24)")

for tag, subset in [("Bottom-10 (likely FN)", bottom10),
                    ("Top-14 (likely TP)", top14)]:
    print(f"\n  --- {tag} ---")
    print(f"    Event count  : mean={subset['event_count'].mean():.1f}, "
          f"median={subset['event_count'].median():.1f}, "
          f"range=[{int(subset['event_count'].min())}, {int(subset['event_count'].max())}]")
    print(f"    Duration (s) : mean={subset['duration_s'].mean():.2f}, "
          f"median={subset['duration_s'].median():.2f}")
    print(f"    Write ratio  : mean={subset['write_ratio'].mean():.3f}")
    print(f"    Rename ratio : mean={subset['rename_ratio'].mean():.4f}")
    print(f"    Mean write sz: mean={subset['mean_write_size'].mean():.1f} B")
    tot_mb = subset["total_bytes_written"].sum() / (1024 * 1024)
    print(f"    Total written: {tot_mb:.2f} MB")

# ---------------------------------------------------------------------------
# 9. Behavioral flags
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] Behavioral flags among eligible malware processes")
print("=" * 80)

eligible_sorted = eligible_sorted.copy()
eligible_sorted["has_renames"] = eligible_sorted["rename_count"] > 0
eligible_sorted["write_heavy"] = eligible_sorted["write_ratio"] > 0.5
eligible_sorted["read_heavy"] = (eligible_sorted["read_count"] / eligible_sorted["event_count"]) > 0.5
eligible_sorted["short_lived"] = eligible_sorted["duration_s"] < 1.0
eligible_sorted["few_events"] = eligible_sorted["event_count"] < 100

flags = ["has_renames", "write_heavy", "read_heavy", "short_lived", "few_events"]
print(f"\n  Flag distribution among {len(eligible_sorted)} eligible processes:")
for col in flags:
    n = int(eligible_sorted[col].sum())
    print(f"    {col:>15s}: {n:>3d} / {len(eligible_sorted)} "
          f"({100*n/len(eligible_sorted):.1f}%)")

# Cross-tabulate short_lived x few_events
print("\n  Cross-tab: short_lived x few_events")
ct = pd.crosstab(eligible_sorted["short_lived"], eligible_sorted["few_events"],
                 margins=True, margins_name="Total")
print(ct.to_string())

# ---------------------------------------------------------------------------
# 10. Tokenization signal analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] Tokenization signal analysis")
print("[INFO] opcode_q = clip(opcode, 0, 1): READ(2)->1, WRITE(1)->1, RENAME(5)->1")
print("[INFO] Since READ and WRITE both map to opcode_q=1, the opcode bit is dead.")
print("[INFO] Effective signal: delta_t(4b), size_q(4b), offset(6b), RENAME(1b).")
print("=" * 80)

# How many processes have ANY renames (the only aux bit with signal)?
n_with_renames = int(eligible_sorted["has_renames"].sum())
print(f"\n  Processes with renames: {n_with_renames} / {len(eligible_sorted)} "
      f"({100*n_with_renames/len(eligible_sorted):.1f}%)")
print(f"  Processes without renames rely ONLY on delta_t + size_q + offset for detection.")

# Size distribution analysis -- does Akira have distinctive write sizes?
print("\n  Write size distribution (eligible malware processes):")
ws = eligible_sorted["median_write_size"]
print(f"    Median of medians: {ws.median():.0f} B")
print(f"    Mean of medians:   {ws.mean():.0f} B")
print(f"    Std of medians:    {ws.std():.0f} B")
print(f"    Min:               {ws.min():.0f} B")
print(f"    Max:               {ws.max():.0f} B")

# Duration analysis
print("\n  Duration distribution (eligible malware processes):")
dur = eligible_sorted["duration_s"]
print(f"    mean={dur.mean():.2f}s, median={dur.median():.2f}s, "
      f"min={dur.min():.2f}s, max={dur.max():.2f}s")

# ---------------------------------------------------------------------------
# Summary / Key findings
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("[INFO] KEY FINDINGS SUMMARY")
print("=" * 80)

total_all = len(prof_df)
n_skipped = int(prof_df["skipped"].sum())
n_elig = len(eligible_sorted)

print(f"""
  1. Total Akira malware processes: {total_all}
     - Skipped (< {MIN_EVENTS} events): {n_skipped}
     - Eligible for detection: {n_elig}

  2. LOFO reports 24 eligible processes (14 TP + 10 FN).
     Matching our eligible count: {n_elig} ({"MATCH" if n_elig == 24 else "MISMATCH -- check"})

  3. Event count is a strong proxy for detectability:
     - Bottom-10 mean events: {bottom10['event_count'].mean():.0f}
     - Top-14 mean events:    {top14['event_count'].mean():.0f}

  4. Processes with very few events (< 100) have minimal I/O signal
     for the uLSTM to learn from, especially with dead opcode_q and
     WaR/RaR bits.

  5. RENAME presence: {n_with_renames}/{n_elig} processes have renames.
     Without renames, detection relies solely on delta_t + size_q + offset.

  6. MBD3_KB=8000 suggests when Akira IS detected, it has already
     written ~8 MB, indicating late detection even for TP cases.
""")
print("[INFO] Analysis complete.")
print("=" * 80)
