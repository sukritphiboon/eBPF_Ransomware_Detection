"""Empirical comparison of CLEAR's 4 overlap features (WaR, RaR, RaW, WaW)
on our v478 dataset.  Produces per-family, per-PID statistics and
Cohen's d effect sizes so we can tell which overlap measure carries
the strongest malware-vs-benign signal.

No production code is touched (tokenizer / model / war_rar.py unchanged).
This is a standalone analysis over raw parquets.

Usage:
    python ML_Pipeline/analysis/eda_overlap_features.py \\
        --data-root D:/DataDrive/dataset_malware_collection_478 \\
        --out-dir   results/v478_eda \\
        --benign-sample 30
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from collections import defaultdict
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
SKIP_PATH = ("_backup_", "schema_backup", "Benign_Only_backup")


def _skip_paths(include_quarantine: bool) -> tuple:
    """Analysis-only switch: ``--include-quarantine`` keeps runs that
    live under a ``_backup_`` subdir (e.g. the VMware variant
    quarantine) while still excluding the schema-unification and
    Benign_Only backup dirs (those duplicate real data).
    """
    if include_quarantine:
        return ("schema_backup", "Benign_Only_backup")
    return SKIP_PATH

# Sensor raw opcode values (per CLAUDE.md): WRITE=1, READ=2, RENAME=5
OP_WRITE = 1
OP_READ = 2

REQUIRED_COLS = ["Timestamp", "Process ID", "OpCode",
                 "Path Name", "Offset (Bytes)", "Size (Bytes)", "Label"]


def _overlap(a_off: int, a_end: int, b_off: int, b_end: int) -> bool:
    return min(a_end, b_end) > max(a_off, b_off)


def _compute_pid_counts(
    opcodes: np.ndarray,
    paths: np.ndarray,
    offsets: np.ndarray,
    sizes: np.ndarray,
) -> Dict[str, int]:
    """Return {total, war, rar, raw, waw} counts for one PID's events
    (assumed timestamp-sorted).  Tracks both last_read and last_write
    per file path, so all 4 CLEAR-style overlap measures fall out of
    the same loop."""
    last_read: Dict[str, Tuple[int, int]] = {}
    last_write: Dict[str, Tuple[int, int]] = {}
    war = rar = raw = waw = 0
    n = len(opcodes)
    for i in range(n):
        op = int(opcodes[i])
        path = paths[i]
        off = int(offsets[i])
        end = off + int(sizes[i])
        if op == OP_WRITE:
            if path in last_read:
                r_off, r_end = last_read[path]
                if _overlap(off, end, r_off, r_end):
                    war += 1
            if path in last_write:
                w_off, w_end = last_write[path]
                if _overlap(off, end, w_off, w_end):
                    waw += 1
            last_write[path] = (off, end)
        elif op == OP_READ:
            if path in last_read:
                r_off, r_end = last_read[path]
                if _overlap(off, end, r_off, r_end):
                    rar += 1
            if path in last_write:
                w_off, w_end = last_write[path]
                if _overlap(off, end, w_off, w_end):
                    raw += 1
            last_read[path] = (off, end)
    return {"total": n, "war": war, "rar": rar, "raw": raw, "waw": waw}


def _process_parquet(
    fp: Path, label_filter: int
) -> List[Dict]:
    """Iterate parquet row groups, keep rows with Label==label_filter,
    group by PID, compute overlap counts.  Returns one dict per PID."""
    try:
        pf = pq.ParquetFile(fp)
    except Exception as e:
        print(f"  [WARN] {fp.name}: {e}")
        return []
    cols = REQUIRED_COLS
    dfs: List[pd.DataFrame] = []
    for rg in range(pf.num_row_groups):
        try:
            tbl = pf.read_row_group(rg, columns=cols)
        except Exception:
            tbl = pf.read_row_group(rg)
        df = tbl.to_pandas()
        del tbl
        if "Label" in df.columns:
            df = df[df["Label"] == label_filter]
        if len(df) > 0:
            dfs.append(df)
        del df
    if not dfs:
        return []
    df = pd.concat(dfs, ignore_index=True)
    del dfs
    out: List[Dict] = []
    for pid, group in df.groupby("Process ID"):
        group = group.sort_values("Timestamp")
        counts = _compute_pid_counts(
            group["OpCode"].to_numpy(),
            group["Path Name"].astype(str).to_numpy(),
            group["Offset (Bytes)"].to_numpy(),
            group["Size (Bytes)"].to_numpy(),
        )
        counts["pid"] = int(pid)
        counts["file"] = fp.name
        out.append(counts)
    del df
    gc.collect()
    return out


def _find_malware_runs(data_root: Path,
                       skip: tuple = SKIP_PATH) -> List[Tuple[str, Path]]:
    """Return [(family, parquet_path), ...] for all malware runs.

    Descends one level into skipped dirs so that quarantined runs are
    still reachable when include_quarantine is on (e.g.
    ``BlackBasta/_vmware_variant_backup_20260420/RUN_.../recording_filtered.parquet``).
    """
    out = []
    for fam in FAMILIES_V478:
        fam_dir = data_root / fam
        if not fam_dir.is_dir():
            continue
        for entry in sorted(fam_dir.iterdir()):
            if not entry.is_dir():
                continue
            # If entry is a run dir directly under the family, just filter.
            if any(s in entry.name for s in skip):
                continue
            run_candidates = [entry]
            # Fall-through: quarantine sub-dirs may contain RUN_* inside.
            if entry.name.startswith("_"):
                run_candidates = sorted(
                    p for p in entry.iterdir() if p.is_dir()
                )
            for run in run_candidates:
                fp = run / "recording_filtered.parquet"
                if not fp.exists():
                    fp = run / "recording.parquet"
                if fp.exists():
                    out.append((fam, fp))
    return out


def _find_benign_parquets(data_root: Path) -> List[Path]:
    benign_dir = data_root / "Benign_Only"
    if not benign_dir.is_dir():
        return []
    return sorted(p for p in benign_dir.glob("*.parquet"))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb)
                       / max(len(a) + len(b) - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return (ma - mb) / pooled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/v478_eda"))
    ap.add_argument("--benign-sample", type=int, default=30,
                    help="Number of benign parquets to sample "
                         "(pass 188 or larger to use all)")
    ap.add_argument("--include-quarantine", action="store_true",
                    help="Include runs whose parent dir matches "
                         "'_backup_' (e.g. VMware variant quarantine). "
                         "Still excludes schema_backup and Benign_Only_backup "
                         "(those are duplicates).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    skip = _skip_paths(args.include_quarantine)
    print(f"[config] include_quarantine={args.include_quarantine}  "
          f"skip={skip}")
    malware_runs = _find_malware_runs(args.data_root, skip=skip)
    print(f"[scan] malware runs found: {len(malware_runs)}")

    # Compute malware per-PID features, tagged by family
    mw_records: List[Dict] = []
    for fam, fp in tqdm(malware_runs, desc="malware"):
        for rec in _process_parquet(fp, label_filter=1):
            rec["family"] = fam
            mw_records.append(rec)
    print(f"[malware] {len(mw_records)} PIDs aggregated")

    # Benign: sample N parquets
    benign_all = _find_benign_parquets(args.data_root)
    benign_sample = rng.sample(benign_all,
                               min(args.benign_sample, len(benign_all)))
    print(f"[benign] sampling {len(benign_sample)}/{len(benign_all)} "
          f"parquet files")

    be_records: List[Dict] = []
    for fp in tqdm(benign_sample, desc="benign"):
        # Benign_Only parquets: Label may or may not be set; treat all as benign
        recs = _process_parquet(fp, label_filter=0)
        if not recs:
            # Some benign parquets have no Label column or everything is 0
            # anyway; fall back to all rows
            recs = _process_parquet(fp, label_filter=-1)  # will match nothing
            # Re-read without label filter
            pf = pq.ParquetFile(fp)
            dfs = []
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=REQUIRED_COLS)
                dfs.append(tbl.to_pandas())
                del tbl
            df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
            recs = []
            if len(df):
                for pid, group in df.groupby("Process ID"):
                    group = group.sort_values("Timestamp")
                    counts = _compute_pid_counts(
                        group["OpCode"].to_numpy(),
                        group["Path Name"].astype(str).to_numpy(),
                        group["Offset (Bytes)"].to_numpy(),
                        group["Size (Bytes)"].to_numpy(),
                    )
                    counts["pid"] = int(pid)
                    counts["file"] = fp.name
                    recs.append(counts)
        for rec in recs:
            rec["family"] = "Benign"
        be_records.extend(recs)
    print(f"[benign] {len(be_records)} PIDs aggregated")

    # Build DataFrame, drop PIDs with too few events to compute rates
    MIN_EVENTS = 50
    all_rec = mw_records + be_records
    df = pd.DataFrame(all_rec)
    df = df[df["total"] >= MIN_EVENTS].reset_index(drop=True)
    for feat in ("war", "rar", "raw", "waw"):
        df[f"{feat}_rate"] = df[feat] / df["total"]

    print(f"[pooled] {len(df)} PIDs after MIN_EVENTS>={MIN_EVENTS} filter "
          f"(malware={len(df[df.family != 'Benign'])}, "
          f"benign={len(df[df.family == 'Benign'])})")

    # ==== Report ====
    out_md = args.out_dir / "overlap_feature_comparison.md"
    out_csv = args.out_dir / "overlap_feature_comparison.csv"
    df.to_csv(out_csv, index=False)

    lines: List[str] = []
    lines.append("# Overlap feature empirical comparison (v478 snapshot)\n")
    lines.append(
        "Per-PID counts of WaR / RaR / RaW / WaW divided by total "
        f"events per PID.  Malware = all PIDs in {len(malware_runs)} "
        f"runs across 14 families (Label==1).  Benign = all PIDs in "
        f"{len(benign_sample)} sampled parquets under Benign_Only/.  "
        f"PIDs with < {MIN_EVENTS} events dropped.\n"
    )

    mw = df[df.family != "Benign"]
    be = df[df.family == "Benign"]
    lines.append("## Overall (malware vs benign)\n")
    lines.append("| Feature | Malware mean | Benign mean | Malware P75 | Benign P75 | Cohen's d | Interpretation |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")

    def _interp(d: float) -> str:
        ad = abs(d)
        if ad < 0.2:
            return "negligible"
        if ad < 0.5:
            return "small"
        if ad < 0.8:
            return "medium"
        if ad < 1.2:
            return "large"
        return "very large"

    feat_stats: Dict[str, Dict] = {}
    for feat in ("war", "rar", "raw", "waw"):
        col = f"{feat}_rate"
        m_arr = mw[col].to_numpy()
        b_arr = be[col].to_numpy()
        d = _cohens_d(m_arr, b_arr)
        feat_stats[feat] = {
            "mw_mean": float(m_arr.mean()) if len(m_arr) else 0.0,
            "mw_p75":  float(np.percentile(m_arr, 75)) if len(m_arr) else 0.0,
            "be_mean": float(b_arr.mean()) if len(b_arr) else 0.0,
            "be_p75":  float(np.percentile(b_arr, 75)) if len(b_arr) else 0.0,
            "cohens_d": d,
        }
        lines.append(
            f"| **{feat.upper()}** | "
            f"{feat_stats[feat]['mw_mean']:.4f} | "
            f"{feat_stats[feat]['be_mean']:.4f} | "
            f"{feat_stats[feat]['mw_p75']:.4f} | "
            f"{feat_stats[feat]['be_p75']:.4f} | "
            f"{d:+.3f} | {_interp(d)} |"
        )

    lines.append("")
    lines.append("Sign of Cohen's d: positive = feature higher in malware.")

    lines.append("\n## Per-family breakdown (malware rate means)\n")
    lines.append("| Family | n PIDs | WaR rate | RaR rate | RaW rate | WaW rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fam in sorted(FAMILIES_V478):
        sub = df[df.family == fam]
        if len(sub) == 0:
            continue
        lines.append(
            f"| {fam} | {len(sub)} | "
            f"{sub['war_rate'].mean():.4f} | "
            f"{sub['rar_rate'].mean():.4f} | "
            f"{sub['raw_rate'].mean():.4f} | "
            f"{sub['waw_rate'].mean():.4f} |"
        )

    lines.append("\n## Ranking by |Cohen's d|\n")
    ranked = sorted(feat_stats.items(),
                    key=lambda kv: abs(kv[1]["cohens_d"]),
                    reverse=True)
    lines.append("| Rank | Feature | d | verdict |")
    lines.append("|:-:|:-:|---:|---|")
    for rank, (feat, s) in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | {feat.upper()} | {s['cohens_d']:+.3f} | "
            f"{_interp(s['cohens_d'])} |"
        )

    # Also save summary JSON
    summary = {
        "n_malware_pids": int(len(mw)),
        "n_benign_pids": int(len(be)),
        "features": feat_stats,
        "ranked": [{"feature": f, **s} for f, s in ranked],
    }
    with open(args.out_dir / "overlap_feature_comparison.json",
              "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[done] -> {out_md}")
    print(f"[done] -> {out_csv}")
    print(f"[done] -> {args.out_dir / 'overlap_feature_comparison.json'}")

    # Pretty-print top-line to stdout
    print("\n" + "=" * 60)
    print("Ranking by Cohen's d:")
    print("=" * 60)
    for rank, (feat, s) in enumerate(ranked, 1):
        print(f"  {rank}. {feat.upper():<5} d={s['cohens_d']:+.3f}   "
              f"({_interp(s['cohens_d'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
