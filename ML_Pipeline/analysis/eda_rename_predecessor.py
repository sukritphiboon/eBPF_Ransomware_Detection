"""For every RENAME event, what was the most recent operation on the
same file path before it?  Classifies into:

    READ   — last op on this path was a READ
    WRITE  — last op on this path was a WRITE
    RENAME — last op on this path was another RENAME
    FIRST  — no prior event on this path (rename is the first thing
             the sensor sees for this file)

Aggregates per-PID, per-family, malware vs benign.

Usage:
    python ML_Pipeline/analysis/eda_rename_predecessor.py \\
        --data-root D:/DataDrive/dataset_merged_v290v478 \\
        --out-dir   results/v478_eda \\
        --benign-sample 188 \\
        --include-quarantine
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter, defaultdict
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
REQUIRED_COLS = ["Timestamp", "Process ID", "OpCode",
                 "Path Name", "Label"]
OP_WRITE = 1
OP_READ = 2
OP_RENAME = 5


def _skip_paths(include_quarantine: bool) -> tuple:
    if include_quarantine:
        return ("schema_backup", "Benign_Only_backup")
    return ("_backup_", "schema_backup", "Benign_Only_backup")


def _classify_rename_predecessors(
    opcodes: np.ndarray,
    paths: np.ndarray,
) -> Dict[str, int]:
    """Walk events in timestamp order; for each RENAME record what the
    previous op was on the same path."""
    last_op: Dict[str, int] = {}
    counts = Counter()
    n_rename_events = 0
    for i in range(len(opcodes)):
        op = int(opcodes[i])
        path = paths[i]
        if op == OP_RENAME:
            n_rename_events += 1
            if path not in last_op:
                counts["FIRST"] += 1
            else:
                prev = last_op[path]
                if prev == OP_READ:
                    counts["READ"] += 1
                elif prev == OP_WRITE:
                    counts["WRITE"] += 1
                elif prev == OP_RENAME:
                    counts["RENAME"] += 1
                else:
                    counts["OTHER"] += 1
        last_op[path] = op
    return {
        "rename_total": n_rename_events,
        "rename_after_read": counts.get("READ", 0),
        "rename_after_write": counts.get("WRITE", 0),
        "rename_after_rename": counts.get("RENAME", 0),
        "rename_after_first": counts.get("FIRST", 0),  # no predecessor
        "rename_after_other": counts.get("OTHER", 0),
    }


def _process_parquet(fp: Path, label_filter: int) -> List[Dict]:
    try:
        pf = pq.ParquetFile(fp)
    except Exception as e:
        print(f"  [WARN] {fp.name}: {e}")
        return []
    dfs = []
    for rg in range(pf.num_row_groups):
        try:
            tbl = pf.read_row_group(rg, columns=REQUIRED_COLS)
        except Exception:
            tbl = pf.read_row_group(rg)
        df = tbl.to_pandas()
        del tbl
        if "Label" in df.columns and label_filter >= 0:
            df = df[df["Label"] == label_filter]
        if len(df):
            dfs.append(df)
    if not dfs:
        return []
    df = pd.concat(dfs, ignore_index=True)
    del dfs
    out: List[Dict] = []
    for pid, group in df.groupby("Process ID"):
        group = group.sort_values("Timestamp")
        c = _classify_rename_predecessors(
            group["OpCode"].to_numpy(),
            group["Path Name"].astype(str).to_numpy(),
        )
        c["pid"] = int(pid)
        c["file"] = fp.name
        c["total_events"] = int(len(group))
        out.append(c)
    del df
    gc.collect()
    return out


def _find_malware_runs(data_root: Path, skip: tuple) -> List[Tuple[str, Path]]:
    out = []
    for fam in FAMILIES_V478:
        fam_dir = data_root / fam
        if not fam_dir.is_dir():
            continue
        for entry in sorted(fam_dir.iterdir()):
            if not entry.is_dir():
                continue
            if any(s in entry.name for s in skip):
                continue
            run_candidates = [entry]
            if entry.name.startswith("_"):
                run_candidates = sorted(p for p in entry.iterdir() if p.is_dir())
            for run in run_candidates:
                fp = run / "recording_filtered.parquet"
                if not fp.exists():
                    fp = run / "recording.parquet"
                if fp.exists():
                    out.append((fam, fp))
    return out


def _find_benign(data_root: Path) -> List[Path]:
    d = data_root / "Benign_Only"
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("*.parquet"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/v478_eda"))
    ap.add_argument("--benign-sample", type=int, default=188)
    ap.add_argument("--include-quarantine", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    skip = _skip_paths(args.include_quarantine)
    print(f"[config] data_root={args.data_root} "
          f"include_quarantine={args.include_quarantine}")

    malware_runs = _find_malware_runs(args.data_root, skip=skip)
    print(f"[scan] malware runs: {len(malware_runs)}")

    mw_recs: List[Dict] = []
    for fam, fp in tqdm(malware_runs, desc="malware"):
        for r in _process_parquet(fp, label_filter=1):
            r["family"] = fam
            mw_recs.append(r)

    benign_all = _find_benign(args.data_root)
    benign_sample = rng.sample(benign_all,
                               min(args.benign_sample, len(benign_all)))
    print(f"[benign] sample {len(benign_sample)}/{len(benign_all)}")

    be_recs: List[Dict] = []
    for fp in tqdm(benign_sample, desc="benign"):
        # Benign parquets: all rows are benign; label_filter=-1 means no filter
        recs = _process_parquet(fp, label_filter=-1)
        if not recs:
            recs = _process_parquet(fp, label_filter=0)
        for r in recs:
            r["family"] = "Benign"
        be_recs.extend(recs)

    df = pd.DataFrame(mw_recs + be_recs)
    # Drop rows with 0 rename events — nothing to analyze
    df = df[df["rename_total"] > 0].reset_index(drop=True)
    print(f"[pids_with_rename] {len(df)}  "
          f"(malware={len(df[df.family!='Benign'])}, "
          f"benign={len(df[df.family=='Benign'])})")

    # Aggregate
    def _pct(row, key):
        return 100.0 * row[key] / max(row["rename_total"], 1)

    for key in ("read", "write", "rename", "first", "other"):
        df[f"pct_after_{key}"] = df.apply(
            lambda r: _pct(r, f"rename_after_{key}")
                      if f"rename_after_{key}" in df.columns else 0,
            axis=1,
        )

    # Build markdown report
    lines: List[str] = []
    lines.append("# RENAME predecessor pattern on same file path\n")
    lines.append(
        f"For every RENAME event (OpCode=5), classify what the "
        f"**last op on the same file path** was.  Input: "
        f"{args.data_root}  (malware runs: {len(malware_runs)}, "
        f"benign parquets: {len(benign_sample)}).  PIDs with zero "
        f"RENAME events are excluded (they have no predecessor to "
        f"classify).\n"
    )

    def _agg_group(subset: pd.DataFrame, label: str) -> Tuple[Dict, int]:
        total_renames = int(subset["rename_total"].sum())
        agg = {}
        for key in ("read", "write", "rename", "first", "other"):
            total_k = int(subset[f"rename_after_{key}"].sum())
            agg[key] = {
                "count": total_k,
                "pct": 100.0 * total_k / max(total_renames, 1),
            }
        return agg, total_renames

    lines.append("## Overall (malware vs benign)\n")
    lines.append("| Group | PIDs | Total RENAMEs | %after READ | %after WRITE | %after RENAME | %FIRST | %OTHER |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, df_g in [("Malware", df[df.family != "Benign"]),
                        ("Benign",  df[df.family == "Benign"])]:
        agg, n = _agg_group(df_g, label)
        lines.append(
            f"| {label} | {len(df_g)} | {n:,} | "
            f"{agg['read']['pct']:.1f} | "
            f"{agg['write']['pct']:.1f} | "
            f"{agg['rename']['pct']:.1f} | "
            f"{agg['first']['pct']:.1f} | "
            f"{agg['other']['pct']:.1f} |"
        )

    lines.append("\n## Per-family breakdown (malware)\n")
    lines.append("| Family | PIDs | Total RENAMEs | %after READ | %after WRITE | %after RENAME | %FIRST |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for fam in sorted(FAMILIES_V478):
        sub = df[df.family == fam]
        if len(sub) == 0:
            continue
        agg, n = _agg_group(sub, fam)
        lines.append(
            f"| {fam} | {len(sub)} | {n:,} | "
            f"{agg['read']['pct']:.1f} | "
            f"{agg['write']['pct']:.1f} | "
            f"{agg['rename']['pct']:.1f} | "
            f"{agg['first']['pct']:.1f} |"
        )

    out_md = args.out_dir / "rename_predecessor_pattern.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    df.to_csv(args.out_dir / "rename_predecessor_pattern.csv", index=False)
    print(f"\n[done] -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
