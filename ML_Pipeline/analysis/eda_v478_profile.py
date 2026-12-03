"""Per-family behavioural profile for the v478 dataset.

Target audience: Chapter 3 Table 3.3 — fills the [TBD] columns for the
four new families (Bert, RAWorld, Royal, SougoLock) and gives the ten
existing families a refreshed comparison baseline.

Reads every run's `recording_filtered.parquet` under
  D:\\DataDrive\\dataset_malware_collection_478\\<Family>\\RUN_*\\
skips the two backup directories created during the 2026-04-18 schema
unification (`_malware_schema_backup_20260418`, `Benign_Only_backup_*`),
and emits one JSON per family plus a combined `summary.{md,csv}`.

Usage:
    python ML_Pipeline/analysis/eda_v478_profile.py \\
        --data-root D:/DataDrive/dataset_malware_collection_478 \\
        --out results/v478_eda
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

FAMILIES_V478 = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]
SKIP_DIR_SUBSTRINGS = ("_backup_", "schema_backup")
OP_WRITE, OP_READ, OP_RENAME = 1, 2, 5

USER_PATH_PREFIXES = ("/home/", "/media/", "/mnt/", "/tmp/")
SYSTEM_PATH_PREFIXES = ("/var/", "/usr/", "/etc/", "/opt/", "/bin/",
                        "/sbin/", "/lib/", "/proc/", "/sys/", "/run/",
                        "/boot/", "/snap/")

COLS = ["Timestamp", "Process ID", "OpCode", "Path Name",
        "Size (Bytes)", "Label"]


def _find_runs(family_dir: Path) -> List[Path]:
    """Return list of recording_filtered.parquet under family_dir, skipping
    backup subtrees."""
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


def _extension(path: str) -> str:
    base = path.rsplit("/", 1)[-1]
    if "." not in base:
        return "(noext)"
    ext = base.rsplit(".", 1)[-1].lower()
    return f".{ext[:12]}" if ext else "(noext)"


def _path_class(path: str) -> str:
    if not path or not path.startswith("/"):
        return "other"
    if any(path.startswith(p) for p in USER_PATH_PREFIXES):
        return "user"
    if any(path.startswith(p) for p in SYSTEM_PATH_PREFIXES):
        return "system"
    return "other"


class FamilyAccumulator:
    """Streaming aggregator so we never hold a full family in RAM.

    BlackBasta has ~173M rows across 37 runs; loading everything at once
    would peak > 20 GB.  We instead iterate parquet row groups and update
    summary stats in place.
    """

    def __init__(self, family: str) -> None:
        self.family = family
        self.total_mw_events = 0
        self.total_events_all = 0
        self.pid_set: set[int] = set()
        self.ts_min = np.inf
        self.ts_max = -np.inf
        self.opcode_counts: Counter = Counter()
        self.ext_counter: Counter = Counter()
        self.path_class_counts: Counter = Counter()
        self.n_runs = 0
        self.write_sizes: List[int] = []
        self.write_size_sum = 0
        self.write_size_count = 0
        self.rename_count = 0

    def ingest_run(self, fp: Path) -> None:
        self.n_runs += 1
        try:
            pf = pq.ParquetFile(fp)
        except Exception as e:
            print(f"  [WARN] {fp.name}: {e}", flush=True)
            return

        for rg in range(pf.num_row_groups):
            try:
                tbl = pf.read_row_group(rg, columns=COLS)
            except Exception:
                # Missing columns; fall back to what's there.
                tbl = pf.read_row_group(rg)
            df = tbl.to_pandas()
            del tbl
            if len(df) == 0:
                continue

            self.total_events_all += len(df)
            mw = df[df["Label"] == 1] if "Label" in df.columns else df
            if len(mw) == 0:
                del df; continue

            self.total_mw_events += len(mw)
            self.pid_set.update(mw["Process ID"].dropna().astype(int).unique().tolist())

            ts = mw["Timestamp"].astype(float)
            ts_min = float(ts.min())
            ts_max = float(ts.max())
            if ts_min < self.ts_min:
                self.ts_min = ts_min
            if ts_max > self.ts_max:
                self.ts_max = ts_max

            op = mw["OpCode"].astype(int)
            self.opcode_counts.update(op.value_counts().to_dict())
            self.rename_count += int((op == OP_RENAME).sum())

            write_mask = (op == OP_WRITE)
            if write_mask.any():
                w_sizes = mw.loc[write_mask, "Size (Bytes)"].astype(int)
                self.write_size_sum += int(w_sizes.sum())
                self.write_size_count += int(len(w_sizes))
                # Reservoir sample for distribution; cap to 200k for P75/median.
                if len(self.write_sizes) < 200_000:
                    take = min(len(w_sizes), 200_000 - len(self.write_sizes))
                    if take > 0:
                        self.write_sizes.extend(w_sizes.iloc[:take].tolist())

                paths = mw.loc[write_mask, "Path Name"].astype(str)
                exts = paths.map(_extension)
                self.ext_counter.update(exts.value_counts().to_dict())
                path_classes = paths.map(_path_class)
                self.path_class_counts.update(path_classes.value_counts().to_dict())

            del df, mw, op
            gc.collect()

    def to_dict(self) -> Dict:
        total_op_raw = sum(self.opcode_counts.values())
        total_op = total_op_raw or 1
        duration = (
            float(self.ts_max - self.ts_min)
            if self.ts_min != np.inf else 0.0
        )
        write_pct = 100 * self.opcode_counts.get(OP_WRITE, 0) / total_op
        read_pct = 100 * self.opcode_counts.get(OP_READ, 0) / total_op
        rename_pct = 100 * self.opcode_counts.get(OP_RENAME, 0) / total_op

        if self.write_sizes:
            ws = np.asarray(self.write_sizes, dtype=np.int64)
            write_med = int(np.median(ws))
            write_p75 = int(np.percentile(ws, 75))
            write_p95 = int(np.percentile(ws, 95))
            write_max = int(ws.max())
            write_mean = int(ws.mean())
        else:
            write_med = write_p75 = write_p95 = write_max = write_mean = 0

        user_writes = self.path_class_counts.get("user", 0)
        sys_writes = self.path_class_counts.get("system", 0)
        tot_writes = max(
            user_writes + sys_writes + self.path_class_counts.get("other", 0),
            1,
        )

        strategy = _classify_strategy(write_pct, rename_pct, write_med)
        pattern = _classify_pattern(self.opcode_counts)

        return {
            "family": self.family,
            "n_runs": self.n_runs,
            "n_pids": len(self.pid_set),
            "pids_per_run": round(len(self.pid_set) / max(self.n_runs, 1), 2),
            "total_mw_events": self.total_mw_events,
            "total_all_events": self.total_events_all,
            "duration_sec": round(duration, 2),
            "events_per_sec": round(
                self.total_mw_events / max(duration, 1e-6), 1
            ),
            "opcode_pct": {
                "WRITE": round(write_pct, 2),
                "READ":  round(read_pct, 2),
                "RENAME": round(rename_pct, 2),
            },
            "read_write_ratio": round(
                self.opcode_counts.get(OP_READ, 0) /
                max(self.opcode_counts.get(OP_WRITE, 0), 1),
                3,
            ),
            "rename_rate_pct_of_writes": (
                None
                if self.opcode_counts.get(OP_WRITE, 0) == 0
                else round(
                    100 * self.rename_count /
                    self.opcode_counts.get(OP_WRITE, 1),
                    2,
                )
            ),
            "rename_rate_pct_of_all": round(
                100 * self.rename_count / total_op, 2
            ),
            "write_size_bytes": {
                "median": write_med, "p75": write_p75,
                "p95": write_p95, "max": write_max, "mean": write_mean,
            },
            "write_total_bytes": self.write_size_sum,
            "write_path_class_pct": {
                "user":   round(100 * user_writes / tot_writes, 2),
                "system": round(100 * sys_writes / tot_writes, 2),
                "other":  round(
                    100 * self.path_class_counts.get("other", 0) / tot_writes,
                    2,
                ),
            },
            "top_ext_on_writes": [
                [e, c] for e, c in self.ext_counter.most_common(10)
            ],
            "encryption_strategy": strategy,
            "pattern": pattern,
        }


def _classify_strategy(write_pct: float, rename_pct: float,
                       write_med: int) -> str:
    """Human-readable label for Ch3 Table 3.3 "Encryption Strategy" column."""
    if write_pct < 5 and rename_pct > 30:
        # See results/v478_eda/guunra_investigation.md — the content
        # rewrite happens via pwritev/io_uring and is not visible to
        # our sensor, so "rename-only" is a sensor-layer observation,
        # not a claim about the malware's true behaviour.
        return "rename-only visible (content rewrite via unhooked syscall path)"
    if rename_pct > 15 and write_pct > 20:
        return "write-then-rename (rewrite bytes + change extension)"
    if 4000 <= write_med <= 10000 and write_pct > 40:
        return f"fixed-block in-place ({write_med}-byte writes)"
    if write_pct > 50 and write_med < 2000:
        return "small-chunk in-place (variable byte writes)"
    if write_pct > 30:
        return "write-dominant"
    return "mixed / low-signal"


def _classify_pattern(opcode_counts: Counter) -> str:
    """Which opcode dominates the live I/O stream."""
    top = opcode_counts.most_common(1)
    if not top:
        return "empty"
    op, _ = top[0]
    return {OP_WRITE: "WRITE-dominant", OP_READ: "READ-dominant",
            OP_RENAME: "RENAME-dominant"}.get(int(op), f"opcode-{op}-dominant")


def analyze_family(family: str, data_root: Path,
                   out_dir: Path) -> Dict:
    family_dir = data_root / family
    runs = _find_runs(family_dir)
    if not runs:
        print(f"[{family}] no recording_filtered.parquet found, skipping",
              flush=True)
        return {"family": family, "skipped": True}

    acc = FamilyAccumulator(family)
    for fp in tqdm(runs, desc=family, leave=False):
        acc.ingest_run(fp)

    result = acc.to_dict()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{family}.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    _write_family_md(result, out_dir / f"{family}.md")
    return result


def _write_family_md(r: Dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {r['family']} behavioural profile (v478)\n\n")
        fh.write(f"- Runs: {r['n_runs']}\n")
        fh.write(f"- Unique PIDs: {r['n_pids']}  ({r['pids_per_run']} per run)\n")
        fh.write(f"- Malware events: {r['total_mw_events']:,}\n")
        fh.write(f"- Duration (min->max ts): {r['duration_sec']:.1f} s\n")
        fh.write(f"- Events/sec: {r['events_per_sec']:,.1f}\n\n")
        fh.write("## Opcode mix (malware events only)\n")
        for k, v in r["opcode_pct"].items():
            fh.write(f"- {k}: {v} %\n")
        fh.write(f"- Read:Write ratio = {r['read_write_ratio']}\n\n")
        fh.write("## Write size (bytes)\n")
        ws = r["write_size_bytes"]
        fh.write(
            f"- median {ws['median']:,}  P75 {ws['p75']:,}  "
            f"P95 {ws['p95']:,}  max {ws['max']:,}  mean {ws['mean']:,}\n\n"
        )
        fh.write(f"Total bytes written: {r['write_total_bytes']:,}\n\n")
        fh.write("## Target paths (write events)\n")
        for k, v in r["write_path_class_pct"].items():
            fh.write(f"- {k}: {v} %\n")
        fh.write("\n## Top extensions (write events)\n")
        for ext, cnt in r["top_ext_on_writes"]:
            fh.write(f"- {ext}: {cnt:,}\n")
        rr_w = r["rename_rate_pct_of_writes"]
        rr_w_str = "n/a (no writes)" if rr_w is None else f"{rr_w}"
        fh.write(
            f"\n## Summary labels (for Ch3 Table 3.3)\n"
            f"- **Encryption Strategy:** {r['encryption_strategy']}\n"
            f"- **Pattern:** {r['pattern']}\n"
            f"- **RENAME % (of writes):** {rr_w_str}\n"
            f"- **RENAME % (of all events):** "
            f"{r['rename_rate_pct_of_all']}\n"
        )


def _write_summary(results: List[Dict], out_dir: Path) -> None:
    rows = []
    for r in results:
        if r.get("skipped"):
            continue
        rows.append({
            "family": r["family"],
            "runs": r["n_runs"],
            "pids": r["n_pids"],
            "mw_events": r["total_mw_events"],
            "duration_sec": r["duration_sec"],
            "write_pct": r["opcode_pct"]["WRITE"],
            "read_pct": r["opcode_pct"]["READ"],
            "rename_pct": r["opcode_pct"]["RENAME"],
            "rename_rate_on_writes": (
                "n/a" if r["rename_rate_pct_of_writes"] is None
                else r["rename_rate_pct_of_writes"]
            ),
            "rename_rate_on_all": r["rename_rate_pct_of_all"],
            "write_median_bytes": r["write_size_bytes"]["median"],
            "write_p75_bytes": r["write_size_bytes"]["p75"],
            "write_total_bytes": r["write_total_bytes"],
            "user_path_pct": r["write_path_class_pct"]["user"],
            "strategy": r["encryption_strategy"],
            "pattern": r["pattern"],
        })

    with open(out_dir / "summary.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(out_dir / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# v478 per-family behavioural summary\n\n")
        fh.write(
            "Numbers come from `recording_filtered.parquet` under every "
            "non-backup RUN_* dir of "
            "`dataset_malware_collection_478`.  Malware events = rows "
            "with Label==1; per-family accumulators iterate parquet "
            "row groups so even BlackBasta (173M events) fits in RAM.\n\n"
        )
        fh.write("## Table 3.3 feed (drop into Chapter 3)\n\n")
        fh.write(
            "| Family | Runs | PIDs | Malware events | "
            "WRITE % | RENAME % of writes | Median write (bytes) | "
            "Encryption Strategy | Pattern |\n"
        )
        fh.write("|---|---:|---:|---:|---:|---:|---:|---|---|\n")
        for r in rows:
            fh.write(
                f"| {r['family']} | {r['runs']} | {r['pids']} | "
                f"{r['mw_events']:,} | {r['write_pct']} | "
                f"{r['rename_rate_on_writes']} | "
                f"{r['write_median_bytes']:,} | "
                f"{r['strategy']} | {r['pattern']} |\n"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path,
                    help="Directory containing <Family>/RUN_*/"
                         "recording_filtered.parquet")
    ap.add_argument("--out", type=Path,
                    default=Path("results/v478_eda"))
    ap.add_argument("--families", nargs="*", default=FAMILIES_V478,
                    help="Restrict to a subset of families")
    args = ap.parse_args()

    if not args.data_root.is_dir():
        print(f"[error] data root not found: {args.data_root}")
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    results: List[Dict] = []
    for fam in args.families:
        print(f"\n=== {fam} ===", flush=True)
        results.append(analyze_family(fam, args.data_root, args.out))

    _write_summary(results, args.out)
    print(f"\n[done] summary -> {args.out}/summary.{{md,csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
