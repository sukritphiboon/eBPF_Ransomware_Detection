"""Temporal burstiness profile for v478 — benign vs malware.

Adds to what `eda_v478_profile.py` produced: per-family *rate*
statistics so Chapter 4 can argue that ransomware I/O is bursty
relative to benign background workload.  Bins events into 1-second
buckets per run, computes events/sec summary plus a burstiness
coefficient (std / mean of per-second counts), and writes a
single markdown table over all 14 malware families + the benign
baseline.

Usage:
    python ML_Pipeline/analysis/eda_v478_temporal.py \\
        --data-root D:/DataDrive/dataset_malware_collection_478 \\
        --out results/v478_eda
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

FAMILIES_V478 = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]
SKIP_DIR_SUBSTRINGS = ("_backup_", "schema_backup")
COLS = ["Timestamp", "Label"]


def _per_second_stats(ts: np.ndarray) -> Dict:
    """Return events-per-second summary for a single run's Timestamp
    array (float seconds)."""
    if len(ts) == 0:
        return {
            "n_events": 0, "duration": 0.0, "mean_eps": 0.0,
            "peak_eps": 0, "p95_eps": 0, "p50_eps": 0,
            "burstiness": 0.0,
        }
    ts = np.asarray(ts, dtype=np.float64)
    t0, t1 = ts.min(), ts.max()
    duration = max(t1 - t0, 1e-6)
    # Integer second bins
    bins = np.floor(ts - t0).astype(np.int64)
    n_bins = int(bins.max()) + 1
    counts = np.bincount(bins, minlength=n_bins).astype(np.int64)
    mean_eps = float(counts.mean())
    std_eps = float(counts.std())
    return {
        "n_events": int(len(ts)),
        "duration": float(duration),
        "mean_eps": round(mean_eps, 2),
        "peak_eps": int(counts.max()),
        "p95_eps":  int(np.percentile(counts, 95)),
        "p50_eps":  int(np.percentile(counts, 50)),
        "burstiness": round(std_eps / max(mean_eps, 1e-6), 3),
    }


def _find_family_runs(family_dir: Path) -> List[Path]:
    hits: List[Path] = []
    if not family_dir.is_dir():
        return hits
    for sub in sorted(family_dir.iterdir()):
        if not sub.is_dir():
            continue
        if any(s in sub.name for s in SKIP_DIR_SUBSTRINGS):
            continue
        fp = sub / "recording_filtered.parquet"
        if fp.exists():
            hits.append(fp)
    return hits


def _ingest_run_ts(fp: Path, label_value: int | None) -> np.ndarray:
    """Collect Timestamp values for rows matching label_value.
    If label_value is None, keep every row."""
    try:
        pf = pq.ParquetFile(fp)
    except Exception as e:
        print(f"  [WARN] {fp.name}: {e}", flush=True)
        return np.empty(0, dtype=np.float64)
    chunks: List[np.ndarray] = []
    for rg in range(pf.num_row_groups):
        try:
            tbl = pf.read_row_group(rg, columns=COLS)
        except Exception:
            tbl = pf.read_row_group(rg)
        df = tbl.to_pandas()
        del tbl
        if len(df) == 0:
            continue
        if label_value is not None and "Label" in df.columns:
            df = df[df["Label"] == label_value]
        if len(df) == 0:
            del df; continue
        chunks.append(df["Timestamp"].astype(float).to_numpy())
        del df
    gc.collect()
    if not chunks:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(chunks)


def _agg_family(family: str, data_root: Path,
                label_value: int) -> Dict:
    runs = _find_family_runs(data_root / family)
    if not runs:
        return {"family": family, "n_runs": 0}
    per_run: List[Dict] = []
    for fp in tqdm(runs, desc=f"{family} ({'mw' if label_value == 1 else 'benign-in-mixed'})",
                   leave=False):
        ts = _ingest_run_ts(fp, label_value)
        per_run.append(_per_second_stats(ts))

    # Aggregate: median across runs so one heavy run doesn't dominate
    def _pick(key: str) -> List[float]:
        return [r[key] for r in per_run if r["n_events"] > 0]

    def _pct(vals: List[float], p: float) -> float:
        return float(np.percentile(vals, p)) if vals else 0.0

    mean_eps = _pick("mean_eps")
    peak_eps = _pick("peak_eps")
    bursts = _pick("burstiness")
    durations = _pick("duration")

    return {
        "family": family,
        "n_runs": len(runs),
        "n_runs_with_events": len(mean_eps),
        "median_mean_eps": round(_pct(mean_eps, 50), 2),
        "p90_mean_eps":  round(_pct(mean_eps, 90), 2),
        "median_peak_eps": round(_pct(peak_eps, 50), 2),
        "p95_peak_eps":  round(_pct(peak_eps, 95), 2),
        "median_burstiness": round(_pct(bursts, 50), 3),
        "median_duration_sec": round(_pct(durations, 50), 1),
    }


def _agg_benign(data_root: Path) -> Dict:
    """Dedicated-benign runs live under dataset_malware_collection_478/
    Benign_Only/ as a flat directory of .parquet files."""
    benign_dir = data_root / "Benign_Only"
    if not benign_dir.is_dir():
        return {"family": "Benign (dedicated)", "n_runs": 0}
    files = sorted(p for p in benign_dir.glob("*.parquet"))
    per_run: List[Dict] = []
    for fp in tqdm(files, desc="Benign (dedicated)", leave=False):
        ts = _ingest_run_ts(fp, label_value=None)  # all rows benign
        per_run.append(_per_second_stats(ts))
    def _pick(key: str) -> List[float]:
        return [r[key] for r in per_run if r["n_events"] > 0]
    mean_eps = _pick("mean_eps")
    peak_eps = _pick("peak_eps")
    bursts = _pick("burstiness")
    durations = _pick("duration")
    return {
        "family": "Benign (dedicated)",
        "n_runs": len(files),
        "n_runs_with_events": len(mean_eps),
        "median_mean_eps": round(float(np.percentile(mean_eps, 50)) if mean_eps else 0, 2),
        "p90_mean_eps":  round(float(np.percentile(mean_eps, 90)) if mean_eps else 0, 2),
        "median_peak_eps": round(float(np.percentile(peak_eps, 50)) if peak_eps else 0, 2),
        "p95_peak_eps":  round(float(np.percentile(peak_eps, 95)) if peak_eps else 0, 2),
        "median_burstiness": round(float(np.percentile(bursts, 50)) if bursts else 0, 3),
        "median_duration_sec": round(float(np.percentile(durations, 50)) if durations else 0, 1),
    }


def _write_summary(rows: List[Dict], out_dir: Path) -> None:
    fields = ["family", "n_runs", "n_runs_with_events",
              "median_mean_eps", "p90_mean_eps",
              "median_peak_eps", "p95_peak_eps",
              "median_burstiness", "median_duration_sec"]
    with open(out_dir / "temporal.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, 0) for k in fields})

    with open(out_dir / "temporal.md", "w", encoding="utf-8") as fh:
        fh.write("# v478 temporal burstiness (benign vs malware)\n\n")
        fh.write(
            "Per-run 1-second bucketing over Timestamp column, "
            "medians reported across runs so that one heavy run "
            "does not dominate.  Burstiness = std/mean of "
            "per-second event counts (higher = more bursty).\n\n"
        )
        fh.write("## Comparison table\n\n")
        fh.write(
            "| Family | Runs (with events) | "
            "Median mean eps | P90 mean eps | "
            "Median peak eps | P95 peak eps | "
            "Median burstiness | Median duration (s) |\n"
        )
        fh.write(
            "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for r in rows:
            fh.write(
                f"| {r['family']} | "
                f"{r['n_runs']} ({r.get('n_runs_with_events', 0)}) | "
                f"{r.get('median_mean_eps', 0)} | "
                f"{r.get('p90_mean_eps', 0)} | "
                f"{r.get('median_peak_eps', 0)} | "
                f"{r.get('p95_peak_eps', 0)} | "
                f"{r.get('median_burstiness', 0)} | "
                f"{r.get('median_duration_sec', 0)} |\n"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", type=Path,
                    default=Path("results/v478_eda"))
    ap.add_argument("--families", nargs="*", default=FAMILIES_V478)
    args = ap.parse_args()

    if not args.data_root.is_dir():
        print(f"[error] data root not found: {args.data_root}")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    rows.append(_agg_benign(args.data_root))
    for fam in args.families:
        print(f"\n=== {fam} ===", flush=True)
        rows.append(_agg_family(fam, args.data_root, label_value=1))

    _write_summary(rows, args.out)
    with open(args.out / "temporal_raw.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\n[done] -> {args.out}/temporal.{{md,csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
