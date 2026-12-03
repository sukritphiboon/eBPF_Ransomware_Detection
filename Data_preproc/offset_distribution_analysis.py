"""Offset-distribution analysis to ground the 10-bit vs 12-bit decision.

Reads parquets per family, focuses on WRITE events (OpCode==1) labeled
Label==1 (malware), and computes:
  - distribution of raw offset values (P50/P90/P95/P99/max)
  - tail fraction: % of writes at offset > {256 KB, 1 MB, 4 MB, 16 MB}
  - alignment: offset modulo {256 B, 512 B, 1 KB, 4 KB} - tells us how
    coarse a granularity is acceptable without losing signal
  - file size distribution (Size (Bytes) of writes - proxy for "what file
    size pattern do malware encrypt")

This is descriptive analysis - no model retrain.  Output is a JSON
summary and stdout table for the Variant B vs hypothetical Variant D
trade-off decision.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

DATA_ROOT = Path(r"C:\Users\sukri\Documents\MyProject\dataset_final_for_ai")
OUT_PATH  = Path(r"C:\Users\sukri\Documents\MyProject\results\bench\offset_distribution_analysis.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

FAMILIES = ["SougoLock", "Akira", "BlackBasta", "Nitrogen", "Monti"]
COVER_PROBES = {
    "256 KB (baseline 6-bit cover)":   256 * 1024,
    "1 MB (Variant B 12-bit cover)":   1024 * 1024,
    "4 MB (Variant D 10-bit @ 4 KB)":  4 * 1024 * 1024,
    "16 MB (12-bit @ 4 KB)":           16 * 1024 * 1024,
    "128 MB (CLEAR 8-bit @ 2 MB)":     128 * 1024 * 1024,
}
ALIGN_PROBES = [256, 512, 1024, 4096, 16384]   # bytes - "if we used this as the unit, how many writes are aligned?"
QUANTILES   = [0.50, 0.90, 0.95, 0.99]

def collect(family: str) -> dict:
    """Concatenate WRITE offset/size arrays for Label==1 events across all
    parquets of `family`.  Reads only the columns we need."""
    family_dir = DATA_ROOT / family
    parquets = sorted(family_dir.rglob("recording_filtered.parquet"))
    if not parquets:
        return {"family": family, "skipped": "no parquets found"}
    print(f"[scan] {family}: {len(parquets)} parquet(s)")

    offsets = []
    sizes   = []
    n_total_events = 0
    n_write_events = 0
    n_runs_seen    = 0
    for p in parquets:
        try:
            df = pd.read_parquet(p, columns=["OpCode", "Size (Bytes)",
                                             "Offset (Bytes)", "Label"])
        except Exception as e:
            print(f"  [WARN] {p.name}: {e}")
            continue
        n_total_events += len(df)
        df = df[(df["Label"] == 1) & (df["OpCode"] == 1)]   # malware writes only
        if df.empty:
            continue
        n_write_events += len(df)
        offsets.append(df["Offset (Bytes)"].to_numpy(dtype=np.int64))
        sizes.append(df["Size (Bytes)"].to_numpy(dtype=np.int64))
        n_runs_seen += 1

    if not offsets:
        return {"family": family, "skipped": "no malware writes"}
    offs = np.concatenate(offsets)
    szs  = np.concatenate(sizes)
    return {
        "family": family,
        "n_parquets":    len(parquets),
        "n_runs_with_malware_writes": n_runs_seen,
        "n_total_events": int(n_total_events),
        "n_malware_write_events": int(len(offs)),
        "offset_stats": {
            "min": int(offs.min()),
            "max": int(offs.max()),
            "mean": float(offs.mean()),
            **{f"p{int(q*100)}": int(np.quantile(offs, q)) for q in QUANTILES},
        },
        "size_stats": {
            "min": int(szs.min()),
            "max": int(szs.max()),
            "mean": float(szs.mean()),
            **{f"p{int(q*100)}": int(np.quantile(szs, q)) for q in QUANTILES},
        },
        "tail_fraction_above_cover": {
            label: float((offs >= cover_bytes).mean())
            for label, cover_bytes in COVER_PROBES.items()
        },
        "alignment_fraction": {
            f"{unit} B": float((offs % unit == 0).mean())
            for unit in ALIGN_PROBES
        },
    }

results = {}
for fam in FAMILIES:
    results[fam] = collect(fam)

# Pretty-print
print("\n" + "=" * 80)
print("OFFSET DISTRIBUTION (malware WRITE events, Label==1, OpCode==1)")
print("=" * 80)

print(f"\n{'Family':<12} {'n_writes':>10} {'P50':>10} {'P95':>12} {'P99':>14} {'max':>16}")
print("-" * 80)
for fam, r in results.items():
    if "skipped" in r:
        print(f"{fam:<12} SKIP: {r['skipped']}")
        continue
    s = r["offset_stats"]
    print(f"{fam:<12} {r['n_malware_write_events']:>10,} "
          f"{s['p50']:>10,} {s['p95']:>12,} {s['p99']:>14,} {s['max']:>16,}")

print(f"\nTail fraction (% of malware writes at offset >= cover):")
print(f"{'Family':<12}", end="")
for label in COVER_PROBES:
    print(f" {label.split(' (')[0]:>12}", end="")
print()
print("-" * 80)
for fam, r in results.items():
    if "skipped" in r:
        continue
    print(f"{fam:<12}", end="")
    for label in COVER_PROBES:
        pct = r["tail_fraction_above_cover"][label] * 100
        print(f" {pct:>11.3f}%", end="")
    print()

print(f"\nAlignment fraction (% of writes where offset % unit == 0):")
print(f"{'Family':<12}", end="")
for unit in ALIGN_PROBES:
    print(f" {unit:>10}B", end="")
print()
print("-" * 80)
for fam, r in results.items():
    if "skipped" in r:
        continue
    print(f"{fam:<12}", end="")
    for unit in ALIGN_PROBES:
        pct = r["alignment_fraction"][f"{unit} B"] * 100
        print(f" {pct:>10.2f}%", end="")
    print()

print(f"\nFile size (Size (Bytes) of malware writes):")
print(f"{'Family':<12} {'P50':>10} {'P95':>12} {'P99':>14} {'max':>16}")
print("-" * 80)
for fam, r in results.items():
    if "skipped" in r:
        continue
    s = r["size_stats"]
    print(f"{fam:<12} {s['p50']:>10,} {s['p95']:>12,} {s['p99']:>14,} {s['max']:>16,}")

OUT_PATH.write_text(json.dumps(results, indent=2))
print(f"\n[save] {OUT_PATH}")
