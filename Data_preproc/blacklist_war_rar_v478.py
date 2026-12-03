"""Blacklist (process-name) before/after WaR & RaR — current v478 portion.

Appendix C.2.4 needs the before/after WaR/RaR rates for the process-name
blacklist {wc, pgrep, ps, awk, top, dirname}. The metrics.json values
(WaR 17.37->23.82, RaR 25.13->32.71) are the correct blacklist effect but
come from the 2026-04-09 v478 precompute (508-file snapshot) — the same
snapshot whose event count (936M/683M) is deprecated and which Tab 4.7
was regenerated away from (commit ee3b20f -> 839.8M/369.4M on the current
280-run v478 portion). For internal consistency this script recomputes
the blacklist WaR/RaR on the SAME current 280-run v478 portion.

"Blacklist" == "noise filter": §3.3.6 uses both terms for the filter that
removes events from those six orchestrator process names. before =
recording.parquet (all events, blacklist processes present); after =
recording_filtered.parquet (blacklist removed).

The parquets already carry precomputed WaR_overlap / RaR_overlap columns,
so this only AGGREGATES them — no overlap recomputation.

Rates reported with two denominators (the metrics.json value ~17-24 is
matched to identify which the thesis used):
  - per-event: overlaps / total_events
  - per-op:    WaR_overlaps / WRITE_events ; RaR_overlaps / READ_events

Output:
  results/bench/blacklist_war_rar_v478.json

Run:
  uv run python Data_preproc/blacklist_war_rar_v478.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset_final_for_ai"
OUT = ROOT / "results" / "bench" / "blacklist_war_rar_v478.json"

FAMILIES = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
            "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
            "Sodinokibi", "SougoLock"]

# Raw-parquet OpCode values (verified 2026-05-31 from recording.parquet):
#   WRITE = 1, READ = 2, RENAME = 5
# WaR_overlap is set only on WRITE events; RaR_overlap only on READ events.
WRITE_OPCODE = 1
READ_OPCODE = 2


def accumulate(parquet_path: Path) -> dict:
    """Sum WaR/RaR overlaps + op counts from one parquet (precomputed columns)."""
    cols = ["OpCode", "WaR_overlap", "RaR_overlap"]
    t = pq.read_table(parquet_path, columns=cols)
    op = t.column("OpCode").to_numpy()
    war = t.column("WaR_overlap").to_numpy()
    rar = t.column("RaR_overlap").to_numpy()
    n = len(op)
    n_write = int((op == WRITE_OPCODE).sum())
    n_read = int((op == READ_OPCODE).sum())
    return {
        "events": n,
        "writes": n_write,
        "reads": n_read,
        "war_overlaps": int(war.sum()),
        "rar_overlaps": int(rar.sum()),
    }


def main():
    t0 = time.time()
    before = {"events": 0, "writes": 0, "reads": 0, "war_overlaps": 0, "rar_overlaps": 0}
    after = {k: 0 for k in before}
    n_v478 = 0

    for fam in FAMILIES:
        for run in sorted((DATA / fam).glob("RUN_*")):
            rp, rf = run / "recording.parquet", run / "recording_filtered.parquet"
            if not rp.exists() or not rf.exists():
                continue
            # v478 only: the two files genuinely differ (v290 are hardlinks)
            if rp.stat().st_ino == rf.stat().st_ino or rp.stat().st_size == rf.stat().st_size:
                continue
            n_v478 += 1
            b = accumulate(rp)
            a = accumulate(rf)
            for k in before:
                before[k] += b[k]
                after[k] += a[k]
        print(f"  scanned through {fam} ... v478 runs so far: {n_v478}")

    def rates(d):
        return {
            "WaR_per_event_pct": round(100 * d["war_overlaps"] / d["events"], 2) if d["events"] else None,
            "RaR_per_event_pct": round(100 * d["rar_overlaps"] / d["events"], 2) if d["events"] else None,
            "WaR_per_write_pct": round(100 * d["war_overlaps"] / d["writes"], 2) if d["writes"] else None,
            "RaR_per_read_pct": round(100 * d["rar_overlaps"] / d["reads"], 2) if d["reads"] else None,
        }

    rb, ra = rates(before), rates(after)

    out = {
        "analysis": "process-name blacklist before/after WaR/RaR (current v478 portion)",
        "blacklist": ["wc", "pgrep", "ps", "awk", "top", "dirname"],
        "scope": f"v478 portion of dataset_final_for_ai ({n_v478} runs where "
                 f"recording.parquet != recording_filtered.parquet)",
        "before_def": "recording.parquet (all events, blacklist processes present)",
        "after_def": "recording_filtered.parquet (blacklist process events removed)",
        "measurement_date": "2026-05-31",
        "note": "WaR_overlap/RaR_overlap are precomputed columns; this only aggregates "
                "them, no overlap recomputation. 'noise filter' and 'process-name "
                "blacklist' are the same mechanism (§3.3.6). Supersedes the 2026-04-09 "
                "v478 508-file precompute (WaR 17.37->23.82, RaR 25.13->32.71) for "
                "consistency with the regenerated Tab 4.7 (280-run current v478 portion).",
        "counts_before": before,
        "counts_after": after,
        "rates_before": rb,
        "rates_after": ra,
        "deltas_pp": {
            "WaR_per_event": round(ra["WaR_per_event_pct"] - rb["WaR_per_event_pct"], 2),
            "RaR_per_event": round(ra["RaR_per_event_pct"] - rb["RaR_per_event_pct"], 2),
            "WaR_per_write": round(ra["WaR_per_write_pct"] - rb["WaR_per_write_pct"], 2),
            "RaR_per_read": round(ra["RaR_per_read_pct"] - rb["RaR_per_read_pct"], 2),
        },
    }
    OUT.write_text(json.dumps(out, indent=2))

    print("=" * 64)
    print(f"v478 runs: {n_v478}   ({time.time()-t0:.0f}s)")
    print(f"before: {before['events']:,} events  ({before['writes']:,} W / {before['reads']:,} R)")
    print(f"after : {after['events']:,} events  ({after['writes']:,} W / {after['reads']:,} R)")
    print()
    print("                     before -> after   (delta pp)")
    print(f"WaR per-event :  {rb['WaR_per_event_pct']:6.2f} -> {ra['WaR_per_event_pct']:6.2f}   ({out['deltas_pp']['WaR_per_event']:+.2f})")
    print(f"RaR per-event :  {rb['RaR_per_event_pct']:6.2f} -> {ra['RaR_per_event_pct']:6.2f}   ({out['deltas_pp']['RaR_per_event']:+.2f})")
    print(f"WaR per-write :  {rb['WaR_per_write_pct']:6.2f} -> {ra['WaR_per_write_pct']:6.2f}   ({out['deltas_pp']['WaR_per_write']:+.2f})")
    print(f"RaR per-read  :  {rb['RaR_per_read_pct']:6.2f} -> {ra['RaR_per_read_pct']:6.2f}   ({out['deltas_pp']['RaR_per_read']:+.2f})")
    print()
    print("Compare to deprecated 2026-04-09 v478 (508-file): WaR 17.37->23.82, RaR 25.13->32.71")
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
