"""Compute WaR / RaR overlap rates on the current merged dataset.

Because `recording_filtered.parquet` in the merged tree is a hardlink
(or byte-identical copy) of `recording.parquet` for every v290 run
(see merge_v290_v478.py lines 98-106), a pre-vs-post-filter
comparison on the merged tree is meaningless.  This script instead
computes a single "current state" snapshot by aggregating the
precomputed `WaR_overlap` and `RaR_overlap` columns across every
parquet in the dataset.

Output breakdown:
  - total / malware-only / benign-only event counts
  - WaR and RaR rates overall and per label class
  - WaR rate restricted to WRITE events (the relevant denominator)
  - RaR rate restricted to READ events

Saves: results/war_rar_merged.json
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

DATASET_ROOT = Path("dataset_final_for_ai")
FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]


def discover_parquets() -> list[tuple[str, Path]]:
    """Yield ('malware' or 'benign', path) for every relevant parquet."""
    out: list[tuple[str, Path]] = []
    for fam in FAMILIES:
        for run in sorted((DATASET_ROOT / fam).glob("RUN_*")):
            pq = run / "recording_filtered.parquet"
            if not pq.exists():
                pq = run / "recording.parquet"
            if pq.exists():
                out.append(("malware_run", pq))
    bd = DATASET_ROOT / "Benign_Only"
    if bd.is_dir():
        for pq in sorted(bd.rglob("*.parquet")):
            out.append(("benign_only", pq))
    return out


def main() -> None:
    totals = {
        "events": 0,
        "mw_events": 0,
        "bn_events": 0,
        "writes": 0, "reads": 0, "renames": 0,
        "mw_writes": 0, "mw_reads": 0,
        "bn_writes": 0, "bn_reads": 0,
        "war_on_writes": 0, "rar_on_reads": 0,
        "mw_war_on_writes": 0, "mw_rar_on_reads": 0,
        "bn_war_on_writes": 0, "bn_rar_on_reads": 0,
    }

    parquets = discover_parquets()
    print(f"[scan] {len(parquets)} parquets to process")

    for src, pq in tqdm(parquets, desc="war_rar"):
        cols = ["OpCode", "Label", "WaR_overlap", "RaR_overlap"]
        try:
            df = pd.read_parquet(pq, columns=cols)
        except Exception as e:
            print(f"  [WARN] skip {pq.name}: {e}")
            continue
        n = len(df)
        if n == 0:
            continue

        writes_mask = df["OpCode"] == 1
        reads_mask = df["OpCode"] == 2
        renames_mask = df["OpCode"] == 5
        mw_mask = df["Label"] > 0
        bn_mask = ~mw_mask

        n_w = int(writes_mask.sum())
        n_r = int(reads_mask.sum())
        n_rn = int(renames_mask.sum())
        n_mw = int(mw_mask.sum())
        n_bn = n - n_mw

        war_w = int(df.loc[writes_mask, "WaR_overlap"].astype("int8").sum())
        rar_r = int(df.loc[reads_mask, "RaR_overlap"].astype("int8").sum())
        mw_war_w = int(df.loc[writes_mask & mw_mask, "WaR_overlap"].astype("int8").sum())
        mw_rar_r = int(df.loc[reads_mask & mw_mask, "RaR_overlap"].astype("int8").sum())
        bn_war_w = war_w - mw_war_w
        bn_rar_r = rar_r - mw_rar_r

        totals["events"] += n
        totals["mw_events"] += n_mw
        totals["bn_events"] += n_bn
        totals["writes"] += n_w
        totals["reads"] += n_r
        totals["renames"] += n_rn
        totals["mw_writes"] += int((writes_mask & mw_mask).sum())
        totals["mw_reads"] += int((reads_mask & mw_mask).sum())
        totals["bn_writes"] += int((writes_mask & bn_mask).sum())
        totals["bn_reads"] += int((reads_mask & bn_mask).sum())
        totals["war_on_writes"] += war_w
        totals["rar_on_reads"] += rar_r
        totals["mw_war_on_writes"] += mw_war_w
        totals["mw_rar_on_reads"] += mw_rar_r
        totals["bn_war_on_writes"] += bn_war_w
        totals["bn_rar_on_reads"] += bn_rar_r

    def pct(num: int, den: int) -> float:
        return 100.0 * num / max(den, 1)

    war_rate_writes_all = pct(totals["war_on_writes"], totals["writes"])
    rar_rate_reads_all = pct(totals["rar_on_reads"], totals["reads"])
    war_rate_events_all = pct(totals["war_on_writes"], totals["events"])
    rar_rate_events_all = pct(totals["rar_on_reads"], totals["events"])

    mw_war_rate_writes = pct(totals["mw_war_on_writes"], totals["mw_writes"])
    mw_rar_rate_reads = pct(totals["mw_rar_on_reads"], totals["mw_reads"])
    bn_war_rate_writes = pct(totals["bn_war_on_writes"], totals["bn_writes"])
    bn_rar_rate_reads = pct(totals["bn_rar_on_reads"], totals["bn_reads"])

    summary = {
        "provenance": {
            "dataset": str(DATASET_ROOT),
            "note": (
                "recording_filtered.parquet in the merged tree is "
                "byte-identical to recording.parquet for v290 runs "
                "(hardlinked by merge_v290_v478.py); a pre/post-filter "
                "comparison on this tree is therefore meaningless.  "
                "These numbers characterise the CURRENT STATE of the "
                "dataset."
            ),
            "n_parquets": len(parquets),
        },
        "counts": totals,
        "rates_pct": {
            "war_per_write_overall": round(war_rate_writes_all, 2),
            "rar_per_read_overall": round(rar_rate_reads_all, 2),
            "war_per_event_overall": round(war_rate_events_all, 2),
            "rar_per_event_overall": round(rar_rate_events_all, 2),
            "mw_war_per_write": round(mw_war_rate_writes, 2),
            "mw_rar_per_read": round(mw_rar_rate_reads, 2),
            "bn_war_per_write": round(bn_war_rate_writes, 2),
            "bn_rar_per_read": round(bn_rar_rate_reads, 2),
        },
    }

    out = Path("results/war_rar_merged.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 64)
    print(f"MERGED DATASET WaR / RaR SUMMARY ({len(parquets)} parquets)")
    print("=" * 64)
    print(f"Events total:   {totals['events']:>15,}")
    print(f"   malware:     {totals['mw_events']:>15,}")
    print(f"   benign:      {totals['bn_events']:>15,}")
    print(f"Writes:         {totals['writes']:>15,}   "
          f"(mw={totals['mw_writes']:,}  bn={totals['bn_writes']:,})")
    print(f"Reads:          {totals['reads']:>15,}   "
          f"(mw={totals['mw_reads']:,}  bn={totals['bn_reads']:,})")
    print(f"Renames:        {totals['renames']:>15,}")
    print()
    print("Rates (per-operation denominators):")
    print(f"  WaR / WRITE  overall      = {war_rate_writes_all:6.2f}%")
    print(f"  WaR / WRITE  malware-only = {mw_war_rate_writes:6.2f}%")
    print(f"  WaR / WRITE  benign-only  = {bn_war_rate_writes:6.2f}%")
    print(f"  RaR / READ   overall      = {rar_rate_reads_all:6.2f}%")
    print(f"  RaR / READ   malware-only = {mw_rar_rate_reads:6.2f}%")
    print(f"  RaR / READ   benign-only  = {bn_rar_rate_reads:6.2f}%")
    print()
    print("Rates (per-event denominator, for direct comparison with v478):")
    print(f"  WaR / total events = {war_rate_events_all:6.2f}%")
    print(f"  RaR / total events = {rar_rate_events_all:6.2f}%")
    print()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
