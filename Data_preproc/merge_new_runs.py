# merge_new_runs.py
# Copy valid new runs from Orchestrator_rw/dataset_malware_collection/
# into dataset_final_for_ai/{Family}/ for Kaggle upload and retraining.
#
# Excludes failed runs (no recording.parquet or < 1000 events).
# Does NOT re-label -- new orchestrator already uses name-based labeling.
#
# Usage:
#     python Data_preproc/merge_new_runs.py [--dry-run]

import os
import sys
import glob
import shutil
import pandas as pd

SRC_DIR  = os.path.join(os.path.dirname(__file__), '..', 'Orchestrator_rw', 'dataset_malware_collection')
DST_DIR  = os.path.join(os.path.dirname(__file__), '..', 'dataset_final_for_ai')
DRY_RUN  = '--dry-run' in sys.argv
MIN_EVENTS = 1000  # skip runs with fewer events (likely failed)

COPY_FILES = ['recording.parquet', 'recording_metadata.json', 'process_tree.parquet']


def parse_family(run_name):
    """Extract family name from run directory name."""
    parts = run_name.split('_')
    if parts[1] == 'MIXED':
        return parts[2]
    return parts[1]


def main():
    if DRY_RUN:
        print('[DRY-RUN] No files will be copied\n')

    run_dirs = sorted(glob.glob(os.path.join(SRC_DIR, 'RUN_*')))
    print(f'[START] Found {len(run_dirs)} run directories in source\n')

    copied = 0
    skipped = 0
    skipped_reasons = []

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)
        family   = parse_family(run_name)

        # Check recording.parquet exists
        rec_path = os.path.join(run_dir, 'recording.parquet')
        if not os.path.exists(rec_path):
            print(f'  [SKIP] {run_name} -- no recording.parquet')
            skipped += 1
            skipped_reasons.append((run_name, 'no recording.parquet'))
            continue

        # Check event count
        try:
            df = pd.read_parquet(rec_path, columns=['Label'])
            n_events = len(df)
            n_mal = int((df['Label'] == 1).sum())
            del df
        except Exception as e:
            print(f'  [SKIP] {run_name} -- cannot read parquet: {e}')
            skipped += 1
            skipped_reasons.append((run_name, str(e)))
            continue

        if n_events < MIN_EVENTS:
            print(f'  [SKIP] {run_name} -- only {n_events} events (min={MIN_EVENTS})')
            skipped += 1
            skipped_reasons.append((run_name, f'{n_events} events'))
            continue

        # Check if already exists in destination
        dst_family_dir = os.path.join(DST_DIR, family)
        dst_run_dir    = os.path.join(dst_family_dir, run_name)

        if os.path.exists(dst_run_dir):
            print(f'  [SKIP] {run_name} -- already exists in destination')
            skipped += 1
            skipped_reasons.append((run_name, 'already exists'))
            continue

        # Copy
        action = 'WOULD COPY' if DRY_RUN else 'COPY'
        print(f'  [{action}] {run_name} -> {family}/ ({n_events:,} events, {n_mal:,} malware)')

        if not DRY_RUN:
            os.makedirs(dst_run_dir, exist_ok=True)
            for fname in COPY_FILES:
                src = os.path.join(run_dir, fname)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(dst_run_dir, fname))

        copied += 1

    print(f'\n[DONE] {copied} runs {"would be " if DRY_RUN else ""}copied, {skipped} skipped')

    if skipped_reasons:
        print('\nSkipped runs:')
        for name, reason in skipped_reasons:
            print(f'  {name}: {reason}')

    # Print final counts per family
    if not DRY_RUN and copied > 0:
        print('\n[DIR] Final dataset_final_for_ai counts:')
        for family_dir in sorted(glob.glob(os.path.join(DST_DIR, '*'))):
            if not os.path.isdir(family_dir):
                continue
            fam = os.path.basename(family_dir)
            runs = [d for d in os.listdir(family_dir) if d.startswith('RUN_')]
            print(f'  {fam:<15} {len(runs)} runs')


if __name__ == '__main__':
    main()
