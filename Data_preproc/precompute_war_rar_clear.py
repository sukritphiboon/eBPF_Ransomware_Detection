"""Precompute CLEAR-FAITHFUL WaR/RaR columns into mirror parquet files.

Differs from precompute_war_rar.py (legacy):
- Uses CLEAR-faithful semantic via inference/war_rar_clear.py
  (full READ-history scan, not last-only).
- Adds NEW columns: WaR_clear, RaR_clear (int8). Preserves all existing
  columns including legacy WaR_overlap / RaR_overlap if present.
- MIRROR output to separate dir --never overwrites source dataset.
- Parallelised with multiprocessing.Pool (--workers N).

Usage on Kaggle (compute -> /kaggle/working then download manually):
    python Data_preproc/precompute_war_rar_clear.py \
        --input-dir "$MERGED" \
        --output-dir /kaggle/working/dataset_war_clear \
        --workers 4

Output layout mirrors input (Q3=m):
    <input_dir>/Akira/RUN_xxx/recording.parquet
        -> <output_dir>/Akira/RUN_xxx/recording.parquet

Skip-existing (Q4=s2): re-reads metadata and skips files whose output
already has both WaR_clear and RaR_clear columns.

Goal: A/B retrain comparison --does CLEAR-faithful WaR improve MDR over
legacy last-read-only WaR? Pre-compute once, train multiple times.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

# Make inference/war_rar_clear importable
HERE = Path(__file__).resolve().parent
INFERENCE = HERE.parent / "inference"
if str(INFERENCE) not in sys.path:
    sys.path.insert(0, str(INFERENCE))

from war_rar_clear import compute_war_rar_batch_clear  # noqa: E402

# Sensor opcodes (BEFORE remap --matches raw parquet OpCode column)
SENSOR_READ = 2
SENSOR_WRITE = 1

SKIP_BASENAMES = ("process_tree", "biosnoop_block_io")

# Mirror lofo_pipeline.discover_files() logic: malware uses *_filtered.parquet,
# benign (Benign_Only/ subtree) uses plain recording.parquet (no _filtered).
DEFAULT_MALWARE_SUFFIX = "_filtered"
BENIGN_DIR_NAME = "Benign_Only"


def _has_clear_columns(fp: Path) -> bool:
    """Return True if parquet file already has WaR_clear and RaR_clear."""
    try:
        cols = pq.read_metadata(str(fp)).schema.names
        return "WaR_clear" in cols and "RaR_clear" in cols
    except Exception:
        return False


def _compute_per_pid(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Group by Process ID, run CLEAR-faithful WaR/RaR per group."""
    n = len(df)
    war = np.zeros(n, dtype=np.int8)
    rar = np.zeros(n, dtype=np.int8)

    op_arr     = df["OpCode"].fillna(-1).to_numpy(dtype=np.int64)
    path_arr   = df["Path Name"].fillna("").astype(str).to_numpy()
    offset_arr = df["Offset (Bytes)"].fillna(0).to_numpy(dtype=np.int64)
    size_arr   = df["Size (Bytes)"].fillna(0).to_numpy(dtype=np.int64)

    for pid, idx in df.groupby("Process ID", sort=False).indices.items():
        if len(idx) == 0:
            continue
        w, r = compute_war_rar_batch_clear(
            op_arr[idx],
            path_arr[idx],
            offset_arr[idx],
            size_arr[idx],
            read_opcode=SENSOR_READ,
            write_opcode=SENSOR_WRITE,
        )
        war[idx] = w.astype(np.int8)
        rar[idx] = r.astype(np.int8)

    return war, rar


def _process_one(rel_path: str, input_dir: str, output_dir: str) -> tuple:
    """Worker for multiprocessing.Pool. Module-level so it pickles.

    Returns (rel_path, status, err, n_events, n_war, n_rar).
    status ∈ {'ok', 'skip', 'fail'}
    """
    in_fp = Path(input_dir) / rel_path
    out_fp = Path(output_dir) / rel_path

    if out_fp.exists() and _has_clear_columns(out_fp):
        return (rel_path, "skip", None, 0, 0, 0)

    try:
        df = pd.read_parquet(in_fp)
        df = df.sort_values(["Process ID", "Timestamp"]).reset_index(drop=True)

        war, rar = _compute_per_pid(df)
        df["WaR_clear"] = war
        df["RaR_clear"] = rar

        out_fp.parent.mkdir(parents=True, exist_ok=True)
        tmp_fp = out_fp.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_fp, index=False, engine="pyarrow")
        os.replace(tmp_fp, out_fp)

        return (rel_path, "ok", None, len(df), int(war.sum()), int(rar.sum()))
    except Exception as e:
        # Clean up partial write
        for p in (out_fp, out_fp.with_suffix(".parquet.tmp")):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        return (rel_path, "fail", str(e), 0, 0, 0)


def _discover_relative(input_dir: Path, malware_suffix: str = DEFAULT_MALWARE_SUFFIX) -> list[str]:
    """All .parquet relative paths under input_dir, mirroring lofo_pipeline
    discover_files() logic to avoid wasted work:

    - Files under Benign_Only/: KEEP only those WITHOUT malware_suffix
    - Files outside Benign_Only/ (malware families): KEEP only those WITH suffix
    - Always skip SKIP_BASENAMES (process_tree, biosnoop_block_io)

    Pass malware_suffix='' to disable filtering (process every parquet).
    """
    files = []
    for p in sorted(input_dir.rglob("*.parquet")):
        if any(s in p.name for s in SKIP_BASENAMES):
            continue

        rel = p.relative_to(input_dir)
        is_benign = BENIGN_DIR_NAME in rel.parts
        stem = p.stem

        if malware_suffix:
            if is_benign:
                # Benign: skip _filtered variants
                if malware_suffix in stem:
                    continue
            else:
                # Malware: keep only with suffix
                if malware_suffix not in stem:
                    continue

        files.append(str(rel))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True,
                        help="Source dataset root (e.g. dataset_final_for_ai)")
    parser.add_argument("--output-dir", required=True,
                        help="Mirror output root (will be created)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Worker processes for multiprocessing.Pool. "
                             "0 = auto (cpu_count).  Kaggle has 4 vCPU.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only first N files (smoke test)")
    parser.add_argument("--malware-suffix", type=str, default=DEFAULT_MALWARE_SUFFIX,
                        help="Suffix that identifies malware parquets to keep "
                             "(default '_filtered' matches lofo_pipeline.discover_files). "
                             "Pass empty string to disable filtering and process "
                             "every parquet (legacy behaviour).")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    n_workers = args.workers if args.workers > 0 else cpu_count()

    if not input_dir.is_dir():
        print(f"ERROR: input-dir not found: {input_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    rel_paths = _discover_relative(input_dir, malware_suffix=args.malware_suffix)
    if args.limit > 0:
        rel_paths = rel_paths[: args.limit]

    print(f"[scan]   {len(rel_paths)} parquets under {input_dir}")
    print(f"[filter] malware_suffix='{args.malware_suffix}'  "
          f"(empty = no filter)")
    print(f"[output] {output_dir}")
    print(f"[pool]   {n_workers} workers (cpu_count={cpu_count()})")
    print()

    fn = partial(_process_one,
                 input_dir=str(input_dir),
                 output_dir=str(output_dir))

    n_ok = n_skip = n_fail = 0
    sum_events = sum_war = sum_rar = 0
    fail_msgs = []

    t0 = time.time()
    if n_workers <= 1:
        iterator = (fn(rp) for rp in rel_paths)
    else:
        pool = Pool(processes=n_workers)
        iterator = pool.imap_unordered(fn, rel_paths, chunksize=1)

    try:
        for rel, status, err, ne, nw, nr in tqdm(
            iterator, total=len(rel_paths), desc="precompute_clear"
        ):
            if status == "ok":
                n_ok += 1
                sum_events += ne
                sum_war += nw
                sum_rar += nr
            elif status == "skip":
                n_skip += 1
            else:
                n_fail += 1
                fail_msgs.append((rel, err))
    finally:
        if n_workers > 1:
            pool.close()
            pool.join()

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done in {elapsed:.0f}s ({elapsed/60:.1f}m)")
    print(f"  built  : {n_ok}")
    print(f"  skip   : {n_skip} (output already has WaR_clear+RaR_clear)")
    print(f"  failed : {n_fail}")
    if sum_events:
        war_pct = sum_war / sum_events * 100
        rar_pct = sum_rar / sum_events * 100
        print(f"  events : {sum_events:,}")
        print(f"  WaR=1  : {sum_war:,} ({war_pct:.2f}%)")
        print(f"  RaR=1  : {sum_rar:,} ({rar_pct:.2f}%)")
    print(f"  output : {output_dir}")

    if fail_msgs:
        print("\n[failures]")
        for rel, err in fail_msgs[:20]:
            print(f"  {rel}: {err}")
        if len(fail_msgs) > 20:
            print(f"  ... {len(fail_msgs) - 20} more")


if __name__ == "__main__":
    main()
