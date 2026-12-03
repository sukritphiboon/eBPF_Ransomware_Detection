"""
Verify precomputed WaR_overlap / RaR_overlap columns in parquet files.
======================================================================
Independent verification script — recomputes WaR/RaR from scratch and
compares against stored columns. Does NOT modify any files.

Usage:
    python Data_preproc/verify_war_rar.py [--sample N] [--family FAMILY]

Options:
    --sample N       Only check N random files (default: all)
    --family FAMILY  Only check one family (e.g. Akira, Benign)
    --verbose        Print per-file details

Output:
    Per-file comparison: stored vs recomputed WaR/RaR counts
    Summary: PASS/FAIL with mismatch details
"""

import os
import sys
import glob
import argparse
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset_final_for_ai')

ALL_FAMILIES = ['Benign'] + [
    'Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
    'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi'
]

SKIP_FILES = ['process_tree', 'biosnoop_block_io']
SENSOR_READ  = 2
SENSOR_WRITE = 1


def recompute_war_rar(df):
    """Recompute WaR/RaR from raw columns (independent of precompute script)."""
    n = len(df)
    war = np.zeros(n, dtype=np.int8)
    rar = np.zeros(n, dtype=np.int8)

    opcodes = df['OpCode'].values
    paths   = df['Path Name'].fillna('').values
    offsets = df['Offset (Bytes)'].fillna(0).values
    sizes   = df['Size (Bytes)'].fillna(0).values
    pids    = df['Process ID'].values

    last_read = {}
    prev_pid  = None

    for i in range(n):
        pid  = int(pids[i])
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        if pid != prev_pid:
            last_read = {}
            prev_pid = pid

        if op == SENSOR_WRITE:
            if path in last_read:
                r_off, r_end = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    war[i] = 1
        elif op == SENSOR_READ:
            if path in last_read:
                r_off, r_end = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    rar[i] = 1
            last_read[path] = (off, end)

    return war, rar


def find_files(family_filter=None):
    files = []
    for fam in ALL_FAMILIES:
        if family_filter and fam.lower() != family_filter.lower():
            continue
        if fam == 'Benign':
            d = os.path.join(DATASET_DIR, 'Benign_Only')
            if os.path.isdir(d):
                for f in sorted(glob.glob(os.path.join(d, '*.parquet'))):
                    files.append((fam, f))
        else:
            d = os.path.join(DATASET_DIR, fam)
            if os.path.isdir(d):
                for f in sorted(glob.glob(os.path.join(d, '**', '*.parquet'),
                                          recursive=True)):
                    if not any(s in os.path.basename(f) for s in SKIP_FILES):
                        files.append((fam, f))
    return files


def main():
    parser = argparse.ArgumentParser(description='Verify WaR/RaR precomputation')
    parser.add_argument('--sample', type=int, default=0,
                        help='Check N random files (0=all)')
    parser.add_argument('--family', type=str, default=None,
                        help='Only check one family')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    files = find_files(args.family)
    if args.sample > 0 and args.sample < len(files):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(files), args.sample, replace=False)
        files = [files[i] for i in sorted(idx)]

    print(f'Verifying {len(files)} files...')

    t0 = time.time()
    passed = 0
    failed = 0
    missing = 0
    mismatches = []

    for family, fp in tqdm(files, desc='Verifying'):
        try:
            df = pd.read_parquet(fp)
            df = df.sort_values(['Process ID', 'Timestamp']).reset_index(drop=True)

            if 'WaR_overlap' not in df.columns or 'RaR_overlap' not in df.columns:
                missing += 1
                if args.verbose:
                    print(f'  MISSING: {fp}')
                continue

            stored_war = df['WaR_overlap'].values
            stored_rar = df['RaR_overlap'].values

            recomp_war, recomp_rar = recompute_war_rar(df)

            war_match = np.array_equal(stored_war, recomp_war)
            rar_match = np.array_equal(stored_rar, recomp_rar)

            if war_match and rar_match:
                passed += 1
                if args.verbose:
                    print(f'  PASS: {os.path.basename(fp)} '
                          f'(WaR={int(stored_war.sum())}, RaR={int(stored_rar.sum())})')
            else:
                failed += 1
                war_diff = int(np.abs(stored_war.astype(int) - recomp_war.astype(int)).sum())
                rar_diff = int(np.abs(stored_rar.astype(int) - recomp_rar.astype(int)).sum())
                mismatches.append({
                    'family': family,
                    'file': os.path.basename(fp),
                    'war_diff': war_diff,
                    'rar_diff': rar_diff,
                    'stored_war': int(stored_war.sum()),
                    'recomp_war': int(recomp_war.sum()),
                    'stored_rar': int(stored_rar.sum()),
                    'recomp_rar': int(recomp_rar.sum()),
                })
                print(f'  FAIL: {os.path.basename(fp)} '
                      f'(WaR diff={war_diff}, RaR diff={rar_diff})')

            del df
        except Exception as e:
            failed += 1
            print(f'  ERROR: {fp}: {e}')

    elapsed = time.time() - t0
    print(f'\n{"=" * 60}')
    print(f'Verification complete in {elapsed:.0f}s')
    print(f'  PASS    : {passed}')
    print(f'  FAIL    : {failed}')
    print(f'  MISSING : {missing} (no WaR_overlap column)')
    print(f'  Total   : {len(files)}')

    if mismatches:
        print(f'\nMismatch details:')
        for m in mismatches[:10]:
            print(f'  {m["family"]}/{m["file"]}: '
                  f'WaR stored={m["stored_war"]} recomp={m["recomp_war"]} diff={m["war_diff"]}, '
                  f'RaR stored={m["stored_rar"]} recomp={m["recomp_rar"]} diff={m["rar_diff"]}')

    if failed == 0 and missing == 0:
        print('\nAll files PASSED verification.')
    elif failed == 0 and missing > 0:
        print(f'\nNo mismatches, but {missing} files missing columns — run precompute first.')


if __name__ == '__main__':
    main()
