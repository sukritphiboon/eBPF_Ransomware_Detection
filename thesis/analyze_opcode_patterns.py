"""
Syscall (OpCode) Pattern Analysis for TRACE Dataset
- Task 1: Syscall frequency per family (malware) + benign baseline
- Task 2: Top bigram/trigram patterns per family + benign
- Task 3: Key observations
"""

import os
import glob
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# Configuration
# ==============================================================================
DATASET_DIR = r"D:\MyProject\dataset_final_for_ai"
OPCODE_MAP = {0: 'READ', 1: 'WRITE', 2: 'OPEN', 3: 'CLOSE', 5: 'RENAME', 6: 'DELETE'}
OPCODE_NAMES = ['READ', 'WRITE', 'OPEN', 'CLOSE', 'RENAME', 'DELETE']
FAMILIES = ['Akira', 'BlackBasta', 'Guunra', 'HelloKitty', 'IceFire',
            'Lockbit', 'Monti', 'Nitrogen', 'RansomEXX', 'Sodinokibi']
MAX_PROCS_NGRAM = 50  # sample limit per family for n-gram analysis
COLS_NEEDED = ['Timestamp', 'Process ID', 'OpCode', 'Label']

# ==============================================================================
# Helpers
# ==============================================================================
def find_recording_files(family_dir):
    """Find all recording.parquet files in a family directory (nested in run folders)."""
    pattern = os.path.join(family_dir, '*', 'recording.parquet')
    files = glob.glob(pattern)
    return files

def find_benign_files():
    """Find all benign parquet files (flat in Benign_Only directory)."""
    benign_dir = os.path.join(DATASET_DIR, 'Benign_Only')
    files = glob.glob(os.path.join(benign_dir, '*.parquet'))
    # Exclude process_tree or biosnoop files
    files = [f for f in files if 'process_tree' not in f and 'biosnoop_block_io' not in f]
    return files

def load_parquet_cols(path, cols):
    """Load specific columns from a parquet file."""
    try:
        df = pd.read_parquet(path, columns=cols)
        return df
    except Exception as e:
        print(f"  [WARN] Failed to read {path}: {e}")
        return None

# ==============================================================================
# Task 1: Syscall Frequency per Family
# ==============================================================================
def compute_opcode_frequencies():
    print("=" * 90)
    print("TASK 1: Syscall (OpCode) Frequency per Family")
    print("=" * 90)

    results = {}  # family -> {total, opcode_counts}

    # --- Malware families ---
    for family in FAMILIES:
        family_dir = os.path.join(DATASET_DIR, family)
        files = find_recording_files(family_dir)
        print(f"  [INFO] {family}: {len(files)} recording files")

        total = 0
        opcode_counts = Counter()

        for f in files:
            df = load_parquet_cols(f, ['OpCode', 'Label'])
            if df is None:
                continue
            # Malware only (Label=1)
            mal = df[df['Label'] == 1]
            if len(mal) == 0:
                continue
            total += len(mal)
            opcode_counts.update(mal['OpCode'].value_counts().to_dict())

        results[family] = {'total': total, 'opcodes': opcode_counts}

    # --- Benign ---
    benign_files = find_benign_files()
    print(f"  [INFO] Benign: {len(benign_files)} files")

    total_b = 0
    opcode_counts_b = Counter()

    for f in benign_files:
        df = load_parquet_cols(f, ['OpCode', 'Label'])
        if df is None:
            continue
        ben = df[df['Label'] == 0]
        total_b += len(ben)
        opcode_counts_b.update(ben['OpCode'].value_counts().to_dict())

    results['Benign'] = {'total': total_b, 'opcodes': opcode_counts_b}

    # --- Also collect benign events from malware run files (Label=0 inside family runs) ---
    total_b_mixed = 0
    opcode_counts_b_mixed = Counter()
    for family in FAMILIES:
        family_dir = os.path.join(DATASET_DIR, family)
        files = find_recording_files(family_dir)
        for f in files:
            df = load_parquet_cols(f, ['OpCode', 'Label'])
            if df is None:
                continue
            ben = df[df['Label'] == 0]
            if len(ben) == 0:
                continue
            total_b_mixed += len(ben)
            opcode_counts_b_mixed.update(ben['OpCode'].value_counts().to_dict())

    results['Benign (in malware runs)'] = {'total': total_b_mixed, 'opcodes': opcode_counts_b_mixed}

    # --- Print table ---
    print()
    header = f"{'Family':<24} | {'Total':>10} | {'READ%':>7} | {'WRITE%':>7} | {'OPEN%':>7} | {'CLOSE%':>7} | {'RENAME%':>7} | {'DELETE%':>7}"
    print(header)
    print("-" * len(header))

    opcode_ints = [0, 1, 2, 3, 5, 6]
    display_order = FAMILIES + ['Benign', 'Benign (in malware runs)']

    for fam in display_order:
        r = results[fam]
        t = r['total']
        if t == 0:
            print(f"{fam:<24} | {'0':>10} | {'N/A':>7} | {'N/A':>7} | {'N/A':>7} | {'N/A':>7} | {'N/A':>7} | {'N/A':>7}")
            continue
        pcts = []
        for op in opcode_ints:
            c = r['opcodes'].get(op, 0)
            pcts.append(f"{c/t*100:6.2f}%")
        print(f"{fam:<24} | {t:>10,} | {pcts[0]:>7} | {pcts[1]:>7} | {pcts[2]:>7} | {pcts[3]:>7} | {pcts[4]:>7} | {pcts[5]:>7}")

    # Also print raw counts table
    print()
    print("--- Raw Counts ---")
    header2 = f"{'Family':<24} | {'Total':>10} | {'READ':>10} | {'WRITE':>10} | {'OPEN':>10} | {'CLOSE':>10} | {'RENAME':>10} | {'DELETE':>10}"
    print(header2)
    print("-" * len(header2))
    for fam in display_order:
        r = results[fam]
        t = r['total']
        counts = [r['opcodes'].get(op, 0) for op in opcode_ints]
        print(f"{fam:<24} | {t:>10,} | {counts[0]:>10,} | {counts[1]:>10,} | {counts[2]:>10,} | {counts[3]:>10,} | {counts[4]:>10,} | {counts[5]:>10,}")

    return results


# ==============================================================================
# Task 2: N-gram Analysis
# ==============================================================================
def compute_ngrams():
    print()
    print("=" * 90)
    print("TASK 2: OpCode Sequence Patterns (Top Bigrams and Trigrams)")
    print("=" * 90)

    all_sources = FAMILIES + ['Benign']

    for source in all_sources:
        print(f"\n{'='*60}")
        print(f"  {source}")
        print(f"{'='*60}")

        if source == 'Benign':
            files = find_benign_files()
            label_filter = 0
        else:
            family_dir = os.path.join(DATASET_DIR, source)
            files = find_recording_files(family_dir)
            label_filter = 1

        if len(files) == 0:
            print("  [WARN] No files found")
            continue

        # Collect per-process opcode sequences
        # We need to group by Process ID within each file
        bigram_counter = Counter()
        trigram_counter = Counter()
        total_bigrams = 0
        total_trigrams = 0
        proc_count = 0
        files_processed = 0

        for f in files:
            df = load_parquet_cols(f, COLS_NEEDED)
            if df is None:
                continue

            filtered = df[df['Label'] == label_filter]
            if len(filtered) == 0:
                continue

            files_processed += 1

            # Sort by timestamp within each process
            filtered = filtered.sort_values(['Process ID', 'Timestamp'])

            # Group by process
            for pid, grp in filtered.groupby('Process ID'):
                if proc_count >= MAX_PROCS_NGRAM and source != 'Benign':
                    break
                opcodes = grp['OpCode'].values
                if len(opcodes) < 2:
                    continue

                # Map to names
                op_names = [OPCODE_MAP.get(o, f'UNK{o}') for o in opcodes]

                # Bigrams
                for i in range(len(op_names) - 1):
                    bg = (op_names[i], op_names[i+1])
                    bigram_counter[bg] += 1
                    total_bigrams += 1

                # Trigrams
                for i in range(len(op_names) - 2):
                    tg = (op_names[i], op_names[i+1], op_names[i+2])
                    trigram_counter[tg] += 1
                    total_trigrams += 1

                proc_count += 1

            if proc_count >= MAX_PROCS_NGRAM and source != 'Benign':
                break

            # For benign, cap at 100 files to keep runtime reasonable
            if source == 'Benign' and files_processed >= 100:
                break

        print(f"  Processes sampled: {proc_count}, Files processed: {files_processed}")
        print(f"  Total bigram transitions: {total_bigrams:,}")
        print(f"  Total trigram transitions: {total_trigrams:,}")

        # Top 10 Bigrams
        print(f"\n  Top-10 Bigrams:")
        print(f"  {'Rank':>4} | {'Bigram':<25} | {'Count':>10} | {'%':>7}")
        print(f"  {'-'*55}")
        for rank, (bg, cnt) in enumerate(bigram_counter.most_common(10), 1):
            pct = cnt / total_bigrams * 100 if total_bigrams > 0 else 0
            label = f"{bg[0]}->{bg[1]}"
            print(f"  {rank:>4} | {label:<25} | {cnt:>10,} | {pct:>6.2f}%")

        # Top 10 Trigrams
        print(f"\n  Top-10 Trigrams:")
        print(f"  {'Rank':>4} | {'Trigram':<35} | {'Count':>10} | {'%':>7}")
        print(f"  {'-'*65}")
        for rank, (tg, cnt) in enumerate(trigram_counter.most_common(10), 1):
            pct = cnt / total_trigrams * 100 if total_trigrams > 0 else 0
            label = f"{tg[0]}->{tg[1]}->{tg[2]}"
            print(f"  {rank:>4} | {label:<35} | {cnt:>10,} | {pct:>6.2f}%")

    return


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    print("[START] OpCode Pattern Analysis for TRACE Dataset")
    print()

    freq_results = compute_opcode_frequencies()
    compute_ngrams()

    # ==============================================================================
    # Task 3: Key Observations
    # ==============================================================================
    print()
    print("=" * 90)
    print("TASK 3: Key Observations (automated)")
    print("=" * 90)

    opcode_ints = [0, 1, 2, 3, 5, 6]

    # Compute percentages for comparison
    pct_table = {}
    for fam in FAMILIES + ['Benign']:
        r = freq_results[fam]
        t = r['total']
        if t == 0:
            continue
        pct_table[fam] = {OPCODE_MAP[op]: r['opcodes'].get(op, 0) / t * 100 for op in opcode_ints}

    if 'Benign' in pct_table:
        benign_write = pct_table['Benign'].get('WRITE', 0)
        benign_rename = pct_table['Benign'].get('RENAME', 0)
        benign_read = pct_table['Benign'].get('READ', 0)

        print(f"\n  [INFO] Benign baseline: WRITE={benign_write:.2f}%, RENAME={benign_rename:.2f}%, READ={benign_read:.2f}%")

        # High WRITE families
        print(f"\n  --- Families with high WRITE% (potential encryption signal) ---")
        for fam in FAMILIES:
            if fam in pct_table:
                w = pct_table[fam].get('WRITE', 0)
                diff = w - benign_write
                if diff > 5:
                    print(f"  [INFO] {fam}: WRITE={w:.2f}% (benign={benign_write:.2f}%, delta=+{diff:.2f}pp)")

        # High RENAME families
        print(f"\n  --- Families with high RENAME% (file renaming signal) ---")
        for fam in FAMILIES:
            if fam in pct_table:
                r_val = pct_table[fam].get('RENAME', 0)
                if r_val > 0.5:
                    print(f"  [INFO] {fam}: RENAME={r_val:.2f}% (benign={benign_rename:.2f}%)")

        # Families similar to benign
        print(f"\n  --- Families closest to benign profile ---")
        for fam in FAMILIES:
            if fam in pct_table:
                dist = sum(abs(pct_table[fam].get(op, 0) - pct_table['Benign'].get(op, 0)) for op in OPCODE_NAMES)
                if dist < 15:
                    print(f"  [WARN] {fam}: L1 distance to benign = {dist:.2f}pp (potentially hard to distinguish)")

        # BlackBasta specific
        print(f"\n  --- BlackBasta Analysis ---")
        if 'BlackBasta' in pct_table:
            bb = pct_table['BlackBasta']
            print(f"  WRITE={bb.get('WRITE',0):.2f}%, READ={bb.get('READ',0):.2f}%, "
                  f"RENAME={bb.get('RENAME',0):.2f}%, OPEN={bb.get('OPEN',0):.2f}%, "
                  f"CLOSE={bb.get('CLOSE',0):.2f}%, DELETE={bb.get('DELETE',0):.2f}%")
            if bb.get('RENAME', 0) < 1.0:
                print(f"  [INFO] BlackBasta has low RENAME% ({bb.get('RENAME',0):.2f}%) - consistent with selective encryption behavior")
            if bb.get('WRITE', 0) < benign_write + 10:
                print(f"  [INFO] BlackBasta WRITE% is not dramatically higher than benign - selective encryption makes it stealthier")

    print(f"\n[OK] Analysis complete.")
