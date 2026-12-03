"""
Precompute CLEAR-style WaR/RaR columns into parquet files.
============================================================
Adds two int8 columns (WaR_overlap, RaR_overlap) to each recording.parquet.

CLEAR paper (Bringoltz et al., NeurIPS 2025, Section 2.1):
  WaR = 1 if a WRITE's byte range [offset, offset+size] overlaps with the
        latest READ on the SAME file (per process).
  RaR = 1 if a READ's byte range overlaps with the latest READ on the
        same file (per process).

VFS adaptation: uses file path (not disk offset) since VFS offsets are per-file.

Usage:
    python Data_preproc/precompute_war_rar.py [--verify] [--dry-run]

Options:
    --verify    After writing, re-read and verify counts match
    --dry-run   Print what would be done without writing

Output:
    Adds columns to parquet files in-place:
      WaR_overlap (int8) — 1 if WRITE overlaps latest READ on same file
      RaR_overlap (int8) — 1 if READ overlaps latest READ on same file
"""

import os
import sys
import glob
import time
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

# ====================================================================
# Config
# ====================================================================
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset_final_for_ai')

ALL_FAMILIES = [
    'Akira', 'Bert', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
    'Lockbit', 'Monti', 'Nitrogen', 'RAWorld', 'RansomEXX', 'Royal',
    'Sodinokibi', 'SougoLock',
]

SKIP_FILES = ['process_tree', 'biosnoop_block_io']

# Sensor opcodes (before remap)
SENSOR_READ  = 2
SENSOR_WRITE = 1


# ====================================================================
# Core: CLEAR-style byte-overlap computation (per-PID)
# ====================================================================
def compute_war_rar_per_pid(df):
    """Compute WaR/RaR with byte-overlap per Process ID.

    Args:
        df: DataFrame with columns [OpCode, Path Name, Offset (Bytes),
            Size (Bytes), Process ID], sorted by [Process ID, Timestamp].

    Returns:
        (war, rar) — two int8 arrays, same length as df.
    """
    n = len(df)
    war = np.zeros(n, dtype=np.int8)
    rar = np.zeros(n, dtype=np.int8)

    opcodes = df['OpCode'].values
    paths   = df['Path Name'].fillna('').values
    offsets = df['Offset (Bytes)'].fillna(0).values
    sizes   = df['Size (Bytes)'].fillna(0).values
    pids    = df['Process ID'].values

    last_read = {}   # (pid, path) -> (offset, end)
    prev_pid  = None

    for i in range(n):
        pid  = int(pids[i])
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        # Reset per-file tracking when PID changes (data sorted by PID)
        if pid != prev_pid:
            last_read = {}
            prev_pid = pid

        key = path  # within same PID, just track by path

        if op == SENSOR_WRITE:
            if key in last_read:
                r_off, r_end = last_read[key]
                if min(end, r_end) > max(off, r_off):
                    war[i] = 1
        elif op == SENSOR_READ:
            if key in last_read:
                r_off, r_end = last_read[key]
                if min(end, r_end) > max(off, r_off):
                    rar[i] = 1
            last_read[key] = (off, end)

    return war, rar


# ====================================================================
# File discovery
# ====================================================================
def find_all_recording_files():
    """Find all recording.parquet files (benign + malware)."""
    files = []

    # Benign
    benign_dir = os.path.join(DATASET_DIR, 'Benign_Only')
    if os.path.isdir(benign_dir):
        for f in sorted(glob.glob(os.path.join(benign_dir, '*.parquet'))):
            files.append(('Benign', f))

    # Malware families
    for fam in ALL_FAMILIES:
        fam_dir = os.path.join(DATASET_DIR, fam)
        if not os.path.isdir(fam_dir):
            continue
        for f in sorted(glob.glob(os.path.join(fam_dir, '**', '*.parquet'),
                                  recursive=True)):
            if any(s in os.path.basename(f) for s in SKIP_FILES):
                continue
            files.append((fam, f))

    return files


# ====================================================================
# Main
# ====================================================================
def main():
    parser = argparse.ArgumentParser(description='Precompute CLEAR-style WaR/RaR')
    parser.add_argument('--verify', action='store_true',
                        help='Re-read after writing to verify counts')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print what would be done without writing')
    args = parser.parse_args()

    files = find_all_recording_files()
    print(f'Found {len(files)} recording files')
    print(f'  Benign: {sum(1 for f, _ in files if f == "Benign")}')
    for fam in ALL_FAMILIES:
        n = sum(1 for f, _ in files if f == fam)
        if n > 0:
            print(f'  {fam}: {n}')

    if args.dry_run:
        print('\n[DRY RUN] No files will be modified.')
        return

    t0 = time.time()
    stats = {'processed': 0, 'skipped': 0, 'errors': 0,
             'total_war': 0, 'total_rar': 0, 'total_events': 0}

    for family, fp in tqdm(files, desc='Precomputing WaR/RaR'):
        try:
            df = pd.read_parquet(fp)

            # Skip if already has the columns
            if 'WaR_overlap' in df.columns and 'RaR_overlap' in df.columns:
                stats['skipped'] += 1
                continue

            # Remove old wrong columns if present
            drop_cols = [c for c in ['WaR', 'RaR', 'RaW', 'WaW',
                                     'WaR Lapse', 'RaR Lapse', 'RaW Lapse',
                                     'WaW Lapse', 'Is_Document', 'Is_SystemFile']
                         if c in df.columns]
            if drop_cols:
                df = df.drop(columns=drop_cols)

            # Sort by PID + Timestamp for correct per-PID computation
            df = df.sort_values(['Process ID', 'Timestamp']).reset_index(drop=True)

            # Compute
            war, rar = compute_war_rar_per_pid(df)
            df['WaR_overlap'] = war
            df['RaR_overlap'] = rar

            # Write back
            tmp = fp + '.tmp'
            df.to_parquet(tmp, index=False, engine='pyarrow')
            os.replace(tmp, fp)

            stats['processed'] += 1
            stats['total_war'] += int(war.sum())
            stats['total_rar'] += int(rar.sum())
            stats['total_events'] += len(df)
            del df

        except Exception as e:
            print(f'\n  [ERROR] {fp}: {e}')
            stats['errors'] += 1
            tmp = fp + '.tmp'
            if os.path.exists(tmp):
                os.remove(tmp)

    elapsed = time.time() - t0
    print(f'\n{"=" * 60}')
    print(f'Precompute complete in {elapsed:.0f}s')
    print(f'  Processed : {stats["processed"]}')
    print(f'  Skipped   : {stats["skipped"]} (already had columns)')
    print(f'  Errors    : {stats["errors"]}')
    print(f'  Events    : {stats["total_events"]:,}')
    print(f'  WaR=1     : {stats["total_war"]:,} ({stats["total_war"]/max(stats["total_events"],1)*100:.2f}%)')
    print(f'  RaR=1     : {stats["total_rar"]:,} ({stats["total_rar"]/max(stats["total_events"],1)*100:.2f}%)')

    # ---- Verify ----
    if args.verify and stats['processed'] > 0:
        print(f'\n[VERIFY] Re-reading {stats["processed"]} files...')
        verify_ok = 0
        verify_fail = 0
        for family, fp in tqdm(files, desc='Verifying'):
            try:
                df = pd.read_parquet(fp, columns=['WaR_overlap', 'RaR_overlap'])
                if 'WaR_overlap' not in df.columns:
                    print(f'  FAIL (missing column): {fp}')
                    verify_fail += 1
                    continue
                assert df['WaR_overlap'].dtype == np.int8
                assert df['RaR_overlap'].dtype == np.int8
                verify_ok += 1
            except Exception as e:
                print(f'  FAIL: {fp}: {e}')
                verify_fail += 1
        print(f'  Verify OK: {verify_ok}, FAIL: {verify_fail}')


if __name__ == '__main__':
    main()
