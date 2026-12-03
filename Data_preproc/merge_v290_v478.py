"""Merge v290 (dataset_final_for_ai) + v478 (dataset_malware_collection_478)
into one hardlink-backed tree: dataset_merged_v290v478.

Dedup rule: same RUN_* directory name = same collection run.  When a run
appears in both, v478 wins (newer unified 8-col schema).  v290-only
runs get symlinks from recording.parquet to recording_filtered.parquet
so the pipeline's default `--suffix "_filtered"` finds them.

Output tree mirrors v478 shape:
    dataset_merged_v290v478/
      <Family>/
        RUN_.../
          recording.parquet              (hardlink from source)
          recording_filtered.parquet     (hardlink; for v290 runs this is
                                          the same file as recording.parquet)
          recording_metadata.json        (hardlink)
          recording_filtered_metadata.json (hardlink if exists)
      Benign_Only/
        balanced_*.parquet               (hardlinks; dedup by filename)

Usage (Windows, same D: volume so os.link works without admin):
    python Data_preproc/merge_v290_v478.py \\
        --v290 D:/DataDrive/dataset_final_for_ai \\
        --v478 D:/DataDrive/dataset_malware_collection_478 \\
        --out  D:/DataDrive/dataset_merged_v290v478
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import List

FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]
SKIP_PATH_SUBSTRINGS = ("_backup_", "schema_backup")
MALWARE_FILES = [
    "recording.parquet",
    "recording_filtered.parquet",
    "recording_metadata.json",
    "recording_filtered_metadata.json",
    "process_tree.parquet",
]


def _link_or_copy(src: Path, dst: Path) -> str:
    """Prefer hard-link, then symbolic link, then copy.

    - hardlink: free on same-volume (Windows NTFS, Linux ext4, Kaggle /kaggle/working).
    - symlink:  works cross-volume (e.g. Kaggle /kaggle/input -> /kaggle/working).
    - copy:     last resort when both fail (e.g. Windows without dev-mode + cross-drive).
    """
    if dst.exists():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _runs_under(family_dir: Path) -> List[str]:
    if not family_dir.is_dir():
        return []
    out: List[str] = []
    for r in sorted(family_dir.iterdir()):
        if not r.is_dir():
            continue
        if any(s in r.name for s in SKIP_PATH_SUBSTRINGS):
            continue
        out.append(r.name)
    return out


def _merge_run(src_run: Path, dst_run: Path, is_v290: bool) -> None:
    """Hard-link every known file; if v290 has only recording.parquet,
    also expose it as recording_filtered.parquet so downstream
    discover_files can find it under the default suffix."""
    dst_run.mkdir(parents=True, exist_ok=True)
    for fname in MALWARE_FILES:
        src_f = src_run / fname
        if src_f.is_file():
            _link_or_copy(src_f, dst_run / fname)

    # v290 has recording.parquet only.  Add a recording_filtered.parquet
    # hardlink pointing at the same data so `--suffix "_filtered"` works.
    has_filt = (dst_run / "recording_filtered.parquet").exists()
    has_rec = (dst_run / "recording.parquet").exists()
    if is_v290 and has_rec and not has_filt:
        _link_or_copy(
            dst_run / "recording.parquet",
            dst_run / "recording_filtered.parquet",
        )


def _merge_benign(v290: Path, v478: Path, out: Path) -> None:
    out_benign = out / "Benign_Only"
    seen: set[str] = set()
    for src_dir in (v478 / "Benign_Only", v290 / "Benign_Only"):
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.glob("*.parquet")):
            if p.name in seen:
                continue
            seen.add(p.name)
            _link_or_copy(p, out_benign / p.name)
    print(f"[benign] linked {len(seen)} unique parquet files")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v290", type=Path, required=True)
    ap.add_argument("--v478", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print plan without linking")
    args = ap.parse_args()

    if not args.v290.is_dir():
        print(f"[error] v290 not a dir: {args.v290}")
        return 2
    if not args.v478.is_dir():
        print(f"[error] v478 not a dir: {args.v478}")
        return 2

    print(f"merging\n  v290 = {args.v290}\n  v478 = {args.v478}\n"
          f"  out  = {args.out}")
    if args.dry_run:
        print("[dry-run] will NOT touch filesystem")

    total_runs = 0
    total_v478 = 0
    total_v290 = 0
    per_family: List[str] = []
    for fam in FAMILIES:
        v290_runs = set(_runs_under(args.v290 / fam))
        v478_runs = set(_runs_under(args.v478 / fam))
        merged_runs = sorted(v290_runs | v478_runs)
        v478_picked = 0
        v290_picked = 0
        for run in merged_runs:
            if run in v478_runs:
                src = args.v478 / fam / run
                is_v290 = False
                v478_picked += 1
            else:
                src = args.v290 / fam / run
                is_v290 = True
                v290_picked += 1
            dst = args.out / fam / run
            if not args.dry_run:
                _merge_run(src, dst, is_v290)
        per_family.append(
            f"  {fam:<14} total={len(merged_runs):>4}  "
            f"from_v478={v478_picked:>4}  from_v290={v290_picked:>4}"
        )
        total_runs += len(merged_runs)
        total_v478 += v478_picked
        total_v290 += v290_picked

    print("\n[per-family]")
    for line in per_family:
        print(line)

    print(f"\n[totals] {total_runs} runs merged  "
          f"({total_v478} from v478, {total_v290} from v290-only)")

    if not args.dry_run:
        _merge_benign(args.v290, args.v478, args.out)
        du = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
        print(f"\n[size] on-disk consumption after hardlink: "
              f"{du / 1e9:.2f} GB (approx zero -- hardlinks share storage)")

    print("\n[done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
