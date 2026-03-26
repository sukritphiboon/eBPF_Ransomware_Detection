"""
Re-label mislabeled parquet files for Sodinokibi and Guunra.

Problem: Old orchestrator versions used process-tree propagation for labeling,
which labeled system processes (dpkg, snap, systemctl, etc.) as malware.

Fix: Apply current labeling logic — only PIDs whose Process Name matches
the malware hash (first 12 chars) or family name get label=1.

Usage:
    python Data_preproc/relabel_mislabeled.py [--dry-run]
"""
import os
import sys
import json
import glob
import pandas as pd

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_ROOT = os.path.join(os.path.dirname(__file__), '..', 'dataset_final_for_ai')
FAMILIES_TO_FIX = ['Sodinokibi', 'Guunra', 'HelloKitty',
                   'Akira', 'BlackBasta', 'IceFire', 'Lockbit',
                   'Monti', 'Nitrogen', 'RansomEXX']
SKIP_FILES = ['process_tree', 'biosnoop_block_io']
DRY_RUN = '--dry-run' in sys.argv

# ── MAIN ──────────────────────────────────────────────────────────────────────
def relabel_run(parquet_path, family):
    """Re-label a single recording.parquet using current keyword-match logic."""
    meta_path = parquet_path.replace('recording.parquet', 'recording_metadata.json')

    # Get malware hash from metadata
    mw_hash = ''
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        mw_hash = meta.get('SHA-256', '')[:12].lower()

    keywords = [k for k in [mw_hash, family.lower()] if k]
    if not keywords:
        print(f'  [WARN] No keywords for {parquet_path}, skipping')
        return 0, 0, 0

    df = pd.read_parquet(parquet_path)

    # Count old labels
    old_mal_pids = set(df[df['Label'] == 1]['Process ID'].unique())

    # EVENT-LEVEL labeling: only label events where Process Name matches keyword
    # This avoids:
    #   - PID-based mislabeling (system processes sharing PID via process tree)
    #   - nohup/launcher events on same PID as malware (via exec())
    pattern = '|'.join(keywords)
    is_malware_event = df['Process Name'].str.lower().str.contains(pattern, na=False)

    old_mal_events = (df['Label'] == 1).sum()
    new_mal_events = is_malware_event.sum()

    if old_mal_events == new_mal_events and (df['Label'] == is_malware_event.astype(int)).all():
        return len(old_mal_pids), len(old_mal_pids), 0

    # Apply new labels
    df['Label'] = 0
    df.loc[is_malware_event, 'Label'] = 1

    new_mal_pids = set(df[df['Label'] == 1]['Process ID'].unique())
    removed_pids = old_mal_pids - new_mal_pids
    event_diff = old_mal_events - new_mal_events
    changes = 1 if event_diff > 0 else 0

    if not DRY_RUN:
        df.to_parquet(parquet_path, index=False)

        # Update metadata
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            meta['Malware Events (Label 1)'] = int(new_mal_events)
            meta['Benign/System Events (Label 0)'] = int(len(df) - new_mal_events)
            meta['relabel_note'] = (
                f'Event-level re-label. '
                f'Malware events: {old_mal_events} -> {new_mal_events} (diff: {event_diff})'
            )
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=4)

    # Report changes
    if removed_pids:
        for pid in sorted(removed_pids):
            name = df[df['Process ID'] == pid]['Process Name'].iloc[0]
            evts = len(df[df['Process ID'] == pid])
            print(f'    [-] PID {pid} "{name}" ({evts} events) -> all label=0')
    if event_diff > 0 and not removed_pids:
        # Events removed from PIDs that still have some malware events (nohup case)
        print(f'    [~] {event_diff} events changed to label=0 (launcher/nohup events on shared PIDs)')

    return len(old_mal_pids), len(new_mal_pids), changes


def main():
    if DRY_RUN:
        print('[DRY-RUN] No files will be modified\n')

    total_fixed = 0

    for family in FAMILIES_TO_FIX:
        family_dir = os.path.join(DATASET_ROOT, family)
        if not os.path.isdir(family_dir):
            print(f'[WARN] {family_dir} not found, skipping')
            continue

        runs = sorted(glob.glob(os.path.join(family_dir, 'RUN_*', 'recording.parquet')))
        print(f'[START] {family}: {len(runs)} runs')

        family_changes = 0
        for parquet_path in runs:
            run_name = os.path.basename(os.path.dirname(parquet_path))
            old_pids, new_pids, changes = relabel_run(parquet_path, family)

            if changes > 0:
                action = 'WOULD FIX' if DRY_RUN else 'FIXED'
                print(f'  [{action}] {run_name}: {old_pids} -> {new_pids} malware PIDs ({changes} removed)')
                family_changes += changes
            else:
                print(f'  [OK] {run_name}: {old_pids} malware PIDs (no change)')

        total_fixed += family_changes
        print(f'  Total changes for {family}: {family_changes}\n')

    action = 'would fix' if DRY_RUN else 'fixed'
    print(f'[DONE] {total_fixed} PIDs {action} across {len(FAMILIES_TO_FIX)} families')


if __name__ == '__main__':
    main()
