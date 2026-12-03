"""Verify the per-family encryption-strategy table for Chapter 4.

For every family in ALL_FAMILIES_V478 this script scans every run,
aggregates WRITE-event sizes and opcode counts across malware-PID
events (Label = 1), and reports:

  - Runs
  - MW events (millions)
  - Rename % (of malware events)
  - WRITE size: pooled median, P05, P95, max, % 1-byte
  - Per-variant median range (min, max of per-hash medians)
  - A short pattern label derived from the numbers

Output:
  - Printed table (thesis-pastable)
  - results/family_encryption_strategy.{json,csv}
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]

DATASET_ROOT = Path("dataset_final_for_ai")


def pct(xs: list[int], p: int) -> int:
    return int(np.percentile(xs, p)) if xs else 0


def classify(n_mw: int, n_writes: int, n_renames: int, median_write: int,
             pct_1byte: float, per_variant_medians: list[int]) -> str:
    if n_mw == 0:
        return "no-events"
    rename_share = n_renames / n_mw
    write_share = n_writes / n_mw
    if rename_share > 0.50:
        return "RENAME-dominant"
    # Bimodal: per-variant medians span > 1 order of magnitude
    if per_variant_medians and max(per_variant_medians) > 10 * max(min(per_variant_medians), 1):
        return "Bimodal (log-spam + encrypt)"
    if pct_1byte > 30:
        return "Log-spam dominant"
    if median_write >= 1000:
        return "Clean bulk encryption"
    if median_write >= 100:
        return "Medium-chunk encryption"
    return "Small-chunk in-place"


def analyze_family(family: str) -> dict:
    fam_dir = DATASET_ROOT / family
    if not fam_dir.is_dir():
        return {"family": family, "error": "missing_dir"}
    runs = sorted(p for p in fam_dir.iterdir() if p.is_dir() and p.name.startswith("RUN_"))

    n_runs = 0
    n_mw_events = 0
    n_mw_writes = 0
    n_mw_reads = 0
    n_mw_renames = 0
    mw_write_sizes: list[int] = []
    by_hash_writes: dict[str, list[int]] = defaultdict(list)

    for run in runs:
        pq = run / "recording_filtered.parquet"
        if not pq.exists():
            pq = run / "recording.parquet"
        if not pq.exists():
            continue
        meta = run / "recording_metadata.json"
        hsh = "?"
        if meta.exists():
            try:
                hsh = (json.loads(meta.read_text()).get("SHA-256", "") or "")[:8]
            except Exception:
                pass
        try:
            df = pd.read_parquet(pq, columns=["OpCode", "Size (Bytes)", "Label"])
        except Exception as e:
            print(f"  [WARN] skip {run.name}: {e}")
            continue

        mw = df[df["Label"] > 0]
        n_runs += 1
        n_mw_events += len(mw)
        w = mw[mw["OpCode"] == 1]
        r = mw[mw["OpCode"] == 2]
        rn = mw[mw["OpCode"] == 5]
        n_mw_writes += len(w)
        n_mw_reads += len(r)
        n_mw_renames += len(rn)
        sizes = w["Size (Bytes)"].astype(int).tolist()
        mw_write_sizes.extend(sizes)
        by_hash_writes[hsh].extend(sizes)

    per_variant_medians = [
        pct(xs, 50) for xs in by_hash_writes.values() if xs
    ]

    pct_1b = (
        100.0 * sum(1 for s in mw_write_sizes if s == 1) / len(mw_write_sizes)
        if mw_write_sizes else 0.0
    )
    pooled_median = pct(mw_write_sizes, 50)

    return {
        "family": family,
        "runs": n_runs,
        "mw_events_M": round(n_mw_events / 1e6, 2),
        "mw_events": n_mw_events,
        "mw_writes": n_mw_writes,
        "mw_reads": n_mw_reads,
        "mw_renames": n_mw_renames,
        "rename_pct_of_mw": round(100.0 * n_mw_renames / max(n_mw_events, 1), 1),
        "write_pooled_median": pooled_median,
        "write_P05": pct(mw_write_sizes, 5),
        "write_P95": pct(mw_write_sizes, 95),
        "write_max": max(mw_write_sizes) if mw_write_sizes else 0,
        "write_pct_1byte": round(pct_1b, 1),
        "n_hashes": len([h for h, xs in by_hash_writes.items() if xs]),
        "per_variant_median_min": min(per_variant_medians) if per_variant_medians else 0,
        "per_variant_median_max": max(per_variant_medians) if per_variant_medians else 0,
        "pattern": classify(
            n_mw_events, n_mw_writes, n_mw_renames, pooled_median,
            pct_1b, per_variant_medians,
        ),
    }


def main() -> None:
    results: list[dict] = []
    for fam in FAMILIES:
        print(f"scanning {fam}...")
        results.append(analyze_family(fam))

    df = pd.DataFrame(results)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "family_encryption_strategy.json").write_text(
        json.dumps(results, indent=2)
    )
    df.to_csv(out_dir / "family_encryption_strategy.csv", index=False)

    print()
    print("=" * 132)
    hdr = (f"{'Family':<12} {'Runs':>5} {'MW(M)':>7} {'Rn%':>6} "
           f"{'W-median':>9} {'W-P05':>6} {'W-P95':>7} {'W-max':>9} "
           f"{'%1B':>6} {'hashes':>7} {'var-med range':>16} {'pattern':<30}")
    print(hdr)
    print("-" * 132)
    for r in results:
        if "error" in r:
            print(f"{r['family']:<12} [error: {r['error']}]")
            continue
        var_range = (
            f"{r['per_variant_median_min']} - {r['per_variant_median_max']}"
            if r['n_hashes'] > 1
            else f"{r['per_variant_median_min']}"
        )
        print(
            f"{r['family']:<12} "
            f"{r['runs']:>5} "
            f"{r['mw_events_M']:>7.1f} "
            f"{r['rename_pct_of_mw']:>5.1f}% "
            f"{r['write_pooled_median']:>9,} "
            f"{r['write_P05']:>6,} "
            f"{r['write_P95']:>7,} "
            f"{r['write_max']:>9,} "
            f"{r['write_pct_1byte']:>5.1f}% "
            f"{r['n_hashes']:>7} "
            f"{var_range:>16} "
            f"{r['pattern']:<30}"
        )
    print()
    print("Legend:")
    print("  W-median = POOLED median of malware WRITE sizes (all events combined)")
    print("  var-med range = min..max of per-hash medians (reveals bimodality)")
    print("  Wide var-med range = family has heterogeneous variants")
    print(f"\nSaved: {out_dir/'family_encryption_strategy.json'}")
    print(f"Saved: {out_dir/'family_encryption_strategy.csv'}")


if __name__ == "__main__":
    main()
