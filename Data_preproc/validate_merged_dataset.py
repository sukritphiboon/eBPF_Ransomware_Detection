# validate_merged_dataset.py
# Quick validation of dataset_final_for_ai after merging new runs.
# Checks: schema consistency, label correctness, duplicates, per-family stats.
#
# Usage:
#     python Data_preproc/validate_merged_dataset.py

import os
import sys
import glob
import json
import pandas as pd
import numpy as np

DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset_final_for_ai')
SKIP_FILES  = ['process_tree', 'biosnoop_block_io']

EXPECTED_COLS = ['Timestamp', 'Process ID', 'Process Name', 'OpCode',
                 'Path Name', 'Offset (Bytes)', 'Size (Bytes)', 'Label']

ALL_FAMILIES = ['Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
                'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi']

# Known malware hashes (first 12 chars) per family — for label verification
# Will be populated from recording_metadata.json
family_hashes = {}

errors   = []
warnings = []


def check_schema(df, filepath):
    """Verify required columns exist."""
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        errors.append(f'SCHEMA: {filepath} missing columns: {missing}')
        return False
    return True


def check_labels(df, family, filepath):
    """Verify labels are 0/1 only and malware Process Name matches family."""
    unique_labels = set(df['Label'].unique())
    if not unique_labels.issubset({0, 1}):
        errors.append(f'LABEL: {filepath} has unexpected labels: {unique_labels}')

    mal = df[df['Label'] == 1]
    if mal.empty:
        warnings.append(f'LABEL: {filepath} has 0 malware events')
        return

    # Check malware process names contain family hash or family name
    mal_names = mal['Process Name'].str.lower().unique()
    family_lower = family.lower()

    for name in mal_names:
        if family_lower not in name and not any(h in name for h in family_hashes.get(family, [])):
            errors.append(f'LABEL: {filepath} malware process "{name}" does not match family "{family}"')


def check_data_quality(df, filepath):
    """Basic data quality checks."""
    # Null checks
    for col in ['Timestamp', 'OpCode', 'Size (Bytes)', 'Label']:
        if col in df.columns and df[col].isna().any():
            n_null = df[col].isna().sum()
            warnings.append(f'NULL: {filepath} has {n_null} nulls in {col}')

    # Negative values
    if 'Size (Bytes)' in df.columns and (df['Size (Bytes)'] < 0).any():
        errors.append(f'NEGATIVE: {filepath} has negative Size (Bytes)')

    if 'Timestamp' in df.columns and (df['Timestamp'] < 0).any():
        n_neg = (df['Timestamp'] < 0).sum()
        warnings.append(f'NEGATIVE: {filepath} has {n_neg} negative timestamps')

    # OpCode values
    if 'OpCode' in df.columns:
        valid_ops = {1, 2, 5}
        actual_ops = set(df['OpCode'].unique())
        invalid = actual_ops - valid_ops
        if invalid:
            warnings.append(f'OPCODE: {filepath} has unexpected opcodes: {invalid}')


def main():
    print('[START] Validating dataset_final_for_ai\n')

    all_runs = []
    family_stats = {}

    for family in ALL_FAMILIES:
        family_dir = os.path.join(DATASET_DIR, family)
        if not os.path.isdir(family_dir):
            errors.append(f'DIR: {family_dir} not found')
            continue

        run_dirs = sorted([d for d in os.listdir(family_dir) if d.startswith('RUN_')])
        family_stats[family] = {
            'n_runs': len(run_dirs),
            'n_events': 0,
            'n_malware_events': 0,
            'n_malware_procs': 0,
            'n_benign_procs': 0,
            'schema_ok': 0,
            'schema_fail': 0,
        }

        for run_name in run_dirs:
            run_dir = os.path.join(family_dir, run_name)
            rec_path = os.path.join(run_dir, 'recording.parquet')

            if not os.path.exists(rec_path):
                errors.append(f'FILE: {rec_path} missing')
                continue

            # Load metadata for hash lookup
            meta_path = os.path.join(run_dir, 'recording_metadata.json')
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, 'r', encoding='utf-8') as f:
                        meta = json.load(f)
                    h = meta.get('SHA-256', '')[:12].lower()
                    if h and family not in family_hashes:
                        family_hashes[family] = []
                    if h and h not in family_hashes.get(family, []):
                        family_hashes.setdefault(family, []).append(h)
                except Exception:
                    pass

            try:
                df = pd.read_parquet(rec_path)
            except Exception as e:
                errors.append(f'READ: {rec_path} failed: {e}')
                continue

            # Schema check
            if check_schema(df, f'{family}/{run_name}'):
                family_stats[family]['schema_ok'] += 1
            else:
                family_stats[family]['schema_fail'] += 1
                del df
                continue

            # Label check
            check_labels(df, family, f'{family}/{run_name}')

            # Data quality
            check_data_quality(df, f'{family}/{run_name}')

            # Stats
            n_total = len(df)
            n_mal   = int((df['Label'] == 1).sum())
            n_mal_procs = df[df['Label'] == 1]['Process ID'].nunique() if n_mal > 0 else 0
            n_ben_procs = df[df['Label'] == 0]['Process ID'].nunique()

            family_stats[family]['n_events'] += n_total
            family_stats[family]['n_malware_events'] += n_mal
            family_stats[family]['n_malware_procs'] += n_mal_procs
            family_stats[family]['n_benign_procs'] += n_ben_procs

            all_runs.append(run_name)
            del df

    # Check for duplicate run names
    from collections import Counter
    run_counts = Counter(all_runs)
    dupes = {k: v for k, v in run_counts.items() if v > 1}
    if dupes:
        for run_name, cnt in dupes.items():
            errors.append(f'DUPLICATE: {run_name} appears {cnt} times')

    # Check benign files
    benign_dir = os.path.join(DATASET_DIR, 'Benign_Only')
    benign_files = glob.glob(os.path.join(benign_dir, '*.parquet')) if os.path.isdir(benign_dir) else []
    # Also check standalone benign at root
    benign_root = glob.glob(os.path.join(DATASET_DIR, '*benign*', '*.parquet'))
    benign_balanced = glob.glob(os.path.join(DATASET_DIR, '*balanced*', '*.parquet'))

    # ── REPORT ──
    print('=' * 80)
    print('1. PER-FAMILY SUMMARY')
    print('=' * 80)
    print(f'{"Family":<15} {"Runs":>6} {"Events":>12} {"Mal Events":>12} {"Mal%":>6} {"MalProcs":>9} {"BenProcs":>9} {"Schema":>8}')
    print('-' * 80)

    total_runs = 0
    total_events = 0
    total_mal_events = 0
    total_mal_procs = 0

    for fam in ALL_FAMILIES:
        s = family_stats.get(fam, {})
        n_runs  = s.get('n_runs', 0)
        n_ev    = s.get('n_events', 0)
        n_mal   = s.get('n_malware_events', 0)
        mal_pct = 100.0 * n_mal / n_ev if n_ev > 0 else 0
        n_mp    = s.get('n_malware_procs', 0)
        n_bp    = s.get('n_benign_procs', 0)
        schema  = f'{s.get("schema_ok",0)}/{n_runs}'

        print(f'{fam:<15} {n_runs:>6} {n_ev:>12,} {n_mal:>12,} {mal_pct:>5.1f}% {n_mp:>9} {n_bp:>9} {schema:>8}')

        total_runs += n_runs
        total_events += n_ev
        total_mal_events += n_mal
        total_mal_procs += n_mp

    print('-' * 80)
    print(f'{"TOTAL":<15} {total_runs:>6} {total_events:>12,} {total_mal_events:>12,} {"":>6} {total_mal_procs:>9}')

    print(f'\nBenign files: {len(benign_files)} (Benign_Only) + {len(benign_root)} (root) + {len(benign_balanced)} (balanced)')

    # ── ERRORS & WARNINGS ──
    print(f'\n{"=" * 80}')
    print(f'2. ERRORS ({len(errors)})')
    print('=' * 80)
    if errors:
        for e in errors:
            print(f'  [ERR] {e}')
    else:
        print('  None')

    print(f'\n{"=" * 80}')
    print(f'3. WARNINGS ({len(warnings)})')
    print('=' * 80)
    if warnings:
        for w in warnings[:20]:
            print(f'  [WARN] {w}')
        if len(warnings) > 20:
            print(f'  ... and {len(warnings) - 20} more')
    else:
        print('  None')

    # ── VERDICT ──
    print(f'\n{"=" * 80}')
    if errors:
        print(f'[FAIL] {len(errors)} errors found -- fix before training')
    else:
        print('[PASS] No errors -- dataset ready for Kaggle upload and training')
    print('=' * 80)

    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
