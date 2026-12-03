"""Verify the Akira median-write-size number for the Ch4 family-comparison table.

Aggregates WRITE-event sizes across ALL 137 Akira runs, broken down by
hash variant, and reports median + distribution.  This checks whether
the '1 byte' median claimed in the Ch4 table is correct or driven
entirely by a single variant (0ee1d284).
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

AKIRA = Path("dataset_final_for_ai/Akira")

all_sizes: list[int] = []
mw_only_sizes: list[int] = []
by_hash: dict[str, list[int]] = defaultdict(list)
by_hash_mw_only: dict[str, list[int]] = defaultdict(list)

runs = sorted(p for p in AKIRA.iterdir() if p.is_dir() and p.name.startswith("RUN_"))
print(f"Scanning {len(runs)} Akira runs...")

for run in runs:
    pq = run / "recording_filtered.parquet"
    if not pq.exists():
        pq = run / "recording.parquet"
    if not pq.exists():
        continue
    meta_path = run / "recording_metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            h = (meta.get("SHA-256", "") or "")[:8]
        except Exception:
            h = "?"
    else:
        h = "?"

    try:
        df = pd.read_parquet(pq, columns=["OpCode", "Size (Bytes)", "Label"])
    except Exception as e:
        print(f"  [WARN] skip {run.name}: {e}")
        continue

    writes = df[df["OpCode"] == 1]
    sizes_all = writes["Size (Bytes)"].astype(int).tolist()
    sizes_mw = writes[writes["Label"] > 0]["Size (Bytes)"].astype(int).tolist()

    all_sizes.extend(sizes_all)
    mw_only_sizes.extend(sizes_mw)
    by_hash[h].extend(sizes_all)
    by_hash_mw_only[h].extend(sizes_mw)

print(f"\nTotal WRITE events collected: {len(all_sizes):,}")
print(f"  of which Label=1 (malware): {len(mw_only_sizes):,}")

def pct(xs, p):
    return int(np.percentile(xs, p)) if xs else 0

print("\n=== Akira WRITE sizes — ALL writes in parquet (label 0 + 1) ===")
print(f"  N       = {len(all_sizes):,}")
print(f"  min     = {min(all_sizes) if all_sizes else 0}")
print(f"  P05     = {pct(all_sizes, 5)}")
print(f"  median  = {pct(all_sizes, 50)}")
print(f"  P95     = {pct(all_sizes, 95)}")
print(f"  max     = {max(all_sizes) if all_sizes else 0}")
print(f"  % = 1 byte: {100*sum(1 for s in all_sizes if s == 1)/max(len(all_sizes),1):.1f}%")

print("\n=== Akira WRITE sizes — MALWARE-PID ONLY (label == 1) ===")
print(f"  N       = {len(mw_only_sizes):,}")
print(f"  min     = {min(mw_only_sizes) if mw_only_sizes else 0}")
print(f"  P05     = {pct(mw_only_sizes, 5)}")
print(f"  median  = {pct(mw_only_sizes, 50)}")
print(f"  P95     = {pct(mw_only_sizes, 95)}")
print(f"  max     = {max(mw_only_sizes) if mw_only_sizes else 0}")
print(f"  % = 1 byte: {100*sum(1 for s in mw_only_sizes if s == 1)/max(len(mw_only_sizes),1):.1f}%")

print("\n=== Median WRITE size by hash (MALWARE-PID only) ===")
rows = []
for h, xs in sorted(by_hash_mw_only.items(), key=lambda kv: -len(kv[1])):
    if not xs:
        continue
    rows.append({
        "hash": h,
        "n_writes": len(xs),
        "median": pct(xs, 50),
        "P05": pct(xs, 5),
        "P95": pct(xs, 95),
        "pct_1byte": round(100 * sum(1 for s in xs if s == 1) / len(xs), 1),
    })
df_by_hash = pd.DataFrame(rows)
print(df_by_hash.to_string(index=False))

print("\n=== Interpretation ===")
# What would the 'correct' number be if we computed per-variant medians
# and took the mean across variants (vs the pooled median)?
per_variant_medians = [r["median"] for r in rows]
if per_variant_medians:
    print(f"  Pooled median (across all malware writes, every variant): "
          f"{pct(mw_only_sizes, 50)} B")
    print(f"  Mean of per-variant medians:  {np.mean(per_variant_medians):.1f} B")
    print(f"  Median of per-variant medians: {int(np.median(per_variant_medians))} B")
