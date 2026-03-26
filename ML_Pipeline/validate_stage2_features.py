# ML_Pipeline/validate_stage2_features.py
# ============================================================
# Validate Stage 2 feature distributions before RF training
# ============================================================
# Loads sample parquets from several families + benign,
# extracts all 11 features, prints distribution stats per class.
# Verifies expected separations (e.g., BlackBasta dominant_write_size_ratio >> benign).
#
# Self-contained: does NOT import Stage2_Classifier (avoids torch/tee side effects).
# ============================================================

import os
import sys
import glob

import numpy as np
import pandas as pd

DATASET_DIR = './dataset_final_for_ai'

READ_OP   = 0
WRITE_OP  = 1
RENAME_OP = 5

STAGE2_FEATURES = [
    'write_size_entropy', 'dominant_write_size_ratio',
    'unique_files_per_event', 'unique_dirs_ratio',
    'write_velocity', 'inter_write_cv',
    'WaW_rate', 'file_ext_diversity',
]

LEGACY_FEATURES = ['WaR_approx', 'RENAME_rate', 'Write_ratio']

ALL_FEATURES = STAGE2_FEATURES + LEGACY_FEATURES

# Families to sample
SAMPLE_FAMILIES = {
    'BlackBasta': 'BlackBasta',
    'Lockbit':    'Lockbit',
    'Akira':      'Akira',
    'HelloKitty': 'HelloKitty',
    'Benign':     'Benign_Only',
}

SKIP = ['process_tree', 'biosnoop_block_io']
MAX_FILES_PER_FAMILY = 5
MIN_EVENTS = 10


# ── Duplicate of extract_stage2_features (avoids importing torch) ────────────
def extract_stage2_features(group):
    n = len(group)
    if n == 0:
        return None

    ops   = group['OpCode'].values
    paths = group['Path Name'].fillna('').values if 'Path Name' in group.columns else np.full(n, '')

    # Legacy features
    write_ratio  = float((ops == WRITE_OP).sum()) / n
    rename_rate  = float((ops == RENAME_OP).sum()) / n

    war_count = 0
    for i in range(1, n):
        if ops[i] == WRITE_OP and ops[i - 1] == READ_OP and paths[i] == paths[i - 1] and paths[i] != '':
            war_count += 1
    war_approx = float(war_count) / n

    # Feature 1: write_size_entropy
    write_mask = (ops == WRITE_OP)
    writes_sz = group.loc[write_mask, 'Size (Bytes)'].values if 'Size (Bytes)' in group.columns else np.array([])
    if len(writes_sz) > 0:
        bins = np.clip(np.floor(np.log2(writes_sz.astype(np.float64) + 1.0)), 0, 15).astype(int)
        counts = np.bincount(bins, minlength=16)
        probs = counts[counts > 0] / counts.sum()
        write_size_entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        write_size_entropy = 0.0

    # Feature 2: dominant_write_size_ratio
    if len(writes_sz) > 0:
        mode_count = int(pd.Series(writes_sz).value_counts().iloc[0])
        dominant_write_size_ratio = float(mode_count) / len(writes_sz)
    else:
        dominant_write_size_ratio = 0.0

    # Feature 3: unique_files_per_event
    valid_paths = pd.Series(paths)
    valid_paths = valid_paths[valid_paths != '']
    unique_files_per_event = float(valid_paths.nunique()) / n if len(valid_paths) > 0 else 0.0

    # Feature 4: unique_dirs_ratio
    if valid_paths.nunique() > 0:
        dirs = valid_paths.apply(lambda p: '/'.join(p.split('/')[:-1]))
        unique_dirs_ratio = float(dirs.nunique()) / valid_paths.nunique()
    else:
        unique_dirs_ratio = 0.0

    # Feature 5: write_velocity
    total_writes = int(write_mask.sum())
    if total_writes > 0:
        ts = group['Timestamp'].values.astype(np.float64)
        elapsed = ts[-1] - ts[0] + 1e-9
        write_velocity = float(total_writes) / elapsed
    else:
        write_velocity = 0.0

    # Feature 6: inter_write_cv
    write_ts = group.loc[write_mask, 'Timestamp'].values.astype(np.float64)
    if len(write_ts) > 1:
        intervals = np.diff(write_ts)
        mean_int = intervals.mean()
        inter_write_cv = float(intervals.std() / mean_int) if mean_int > 0 else 0.0
    else:
        inter_write_cv = 0.0

    # Feature 7: WaW_rate
    if total_writes > 1:
        waw_count = int(((ops[1:] == WRITE_OP) & (ops[:-1] == WRITE_OP)).sum())
        waw_rate = float(waw_count) / total_writes
    else:
        waw_rate = 0.0

    # Feature 8: file_ext_diversity
    if valid_paths.nunique() > 0:
        exts = valid_paths.apply(lambda p: os.path.splitext(p)[1].lower())
        exts = exts[exts != '']
        file_ext_diversity = float(exts.nunique()) / valid_paths.nunique() if len(exts) > 0 else 0.0
    else:
        file_ext_diversity = 0.0

    return {
        'write_size_entropy':        write_size_entropy,
        'dominant_write_size_ratio': dominant_write_size_ratio,
        'unique_files_per_event':    unique_files_per_event,
        'unique_dirs_ratio':         unique_dirs_ratio,
        'write_velocity':            write_velocity,
        'inter_write_cv':            inter_write_cv,
        'WaW_rate':                  waw_rate,
        'file_ext_diversity':        file_ext_diversity,
        'WaR_approx':  war_approx,
        'RENAME_rate': rename_rate,
        'Write_ratio': write_ratio,
    }


def gather_files(family_dir, max_files):
    files = sorted(glob.glob(os.path.join(family_dir, '**', '*.parquet'), recursive=True))
    files = [f for f in files if not any(s in os.path.basename(f) for s in SKIP)]
    return files[:max_files]


def main():
    print('=' * 70)
    print('[START] Stage 2 Feature Validation')
    print('=' * 70)

    all_rows = []

    COLS = ['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)',
            'Offset (Bytes)', 'Label', 'Path Name']

    for label_name, subdir in SAMPLE_FAMILIES.items():
        family_dir = os.path.join(DATASET_DIR, subdir)
        if not os.path.isdir(family_dir):
            print(f'  [WARN] Directory not found: {family_dir}')
            continue

        files = gather_files(family_dir, MAX_FILES_PER_FAMILY)
        print(f'\n[DIR] {label_name}: {len(files)} files')

        for fp in files:
            try:
                avail = []
                for c in COLS:
                    try:
                        pd.read_parquet(fp, columns=[c])
                        avail.append(c)
                    except Exception:
                        pass
                df = pd.read_parquet(fp, columns=avail)
                df = df.sort_values(['Process ID', 'Timestamp'])

                for pid, grp in df.groupby('Process ID'):
                    if len(grp) < MIN_EVENTS:
                        continue
                    feats = extract_stage2_features(grp)
                    if feats is None:
                        continue
                    true_label = 1 if grp['Label'].max() > 0 else 0
                    feats['label'] = true_label
                    feats['family'] = label_name
                    feats['pid'] = pid
                    feats['n_events'] = len(grp)
                    all_rows.append(feats)
            except Exception as e:
                print(f'  [WARN] skip {os.path.basename(fp)}: {e}')

    if not all_rows:
        print('[ERR] No features extracted')
        sys.exit(1)

    df_all = pd.DataFrame(all_rows)
    print(f'\n[OK] Extracted features for {len(df_all)} processes')
    print(f'     Families: {df_all["family"].value_counts().to_dict()}')
    print(f'     Labels  : benign={int((df_all["label"]==0).sum())}  '
          f'malware={int((df_all["label"]==1).sum())}')

    # ── NaN / Inf check ──────────────────────────────────────────────────────
    print('\n--- NaN / Inf Check ---')
    ok = True
    for feat in ALL_FEATURES:
        nan_ct  = int(df_all[feat].isna().sum())
        inf_ct  = int(np.isinf(df_all[feat].values).sum())
        if nan_ct > 0 or inf_ct > 0:
            print(f'  [WARN] {feat}: NaN={nan_ct}  Inf={inf_ct}')
            ok = False
    if ok:
        print('  [PASS] No NaN or Inf values')

    # ── Per-feature distribution by class ────────────────────────────────────
    print('\n--- Feature Distributions by Class ---')
    print(f'{"Feature":<28} {"Class":<8} {"Mean":>10} {"Std":>10} {"Min":>10} {"Max":>10}')
    print('-' * 78)
    for feat in ALL_FEATURES:
        for cls, cls_name in [(0, 'Benign'), (1, 'Malware')]:
            vals = df_all.loc[df_all['label'] == cls, feat].values
            if len(vals) == 0:
                continue
            print(f'{feat:<28} {cls_name:<8} {vals.mean():>10.4f} {vals.std():>10.4f} '
                  f'{vals.min():>10.4f} {vals.max():>10.4f}')
        print()

    # ── Per-family breakdown for key features ────────────────────────────────
    print('\n--- Key Features by Family ---')
    key_feats = ['write_size_entropy', 'dominant_write_size_ratio',
                 'unique_files_per_event', 'WaW_rate', 'file_ext_diversity']
    for feat in key_feats:
        print(f'\n  {feat}:')
        for family in sorted(df_all['family'].unique()):
            vals = df_all.loc[df_all['family'] == family, feat].values
            if len(vals) == 0:
                continue
            print(f'    {family:<15} mean={vals.mean():.4f}  std={vals.std():.4f}  '
                  f'min={vals.min():.4f}  max={vals.max():.4f}  n={len(vals)}')

    # ── Expected separation checks ───────────────────────────────────────────
    print('\n--- Separation Checks ---')

    def check(name, condition, msg_pass, msg_fail):
        if condition:
            print(f'  [PASS] {name}: {msg_pass}')
        else:
            print(f'  [FAIL] {name}: {msg_fail}')

    bb = df_all[df_all['family'] == 'BlackBasta']
    benign = df_all[df_all['label'] == 0]
    malware = df_all[df_all['label'] == 1]

    if len(bb) > 0 and len(benign) > 0:
        check('BlackBasta dominant_write_size_ratio',
              bb['dominant_write_size_ratio'].mean() > 0.5,
              f'BB={bb["dominant_write_size_ratio"].mean():.3f} > 0.5',
              f'BB={bb["dominant_write_size_ratio"].mean():.3f} <= 0.5 (expected high)')

        check('BlackBasta write_size_entropy < benign',
              bb['write_size_entropy'].mean() < benign['write_size_entropy'].mean(),
              f'BB={bb["write_size_entropy"].mean():.3f} < benign={benign["write_size_entropy"].mean():.3f}',
              f'BB={bb["write_size_entropy"].mean():.3f} >= benign={benign["write_size_entropy"].mean():.3f}')

    if len(malware) > 0 and len(benign) > 0:
        check('Malware unique_files_per_event > benign',
              malware['unique_files_per_event'].mean() > benign['unique_files_per_event'].mean(),
              f'mal={malware["unique_files_per_event"].mean():.4f} > ben={benign["unique_files_per_event"].mean():.4f}',
              f'mal={malware["unique_files_per_event"].mean():.4f} <= ben={benign["unique_files_per_event"].mean():.4f}')

        check('Malware WaW_rate > benign',
              malware['WaW_rate'].mean() > benign['WaW_rate'].mean(),
              f'mal={malware["WaW_rate"].mean():.4f} > ben={benign["WaW_rate"].mean():.4f}',
              f'mal={malware["WaW_rate"].mean():.4f} <= ben={benign["WaW_rate"].mean():.4f}')

    # ── Zero-variance check ──────────────────────────────────────────────────
    print('\n--- Zero-Variance Check ---')
    any_zero = False
    for feat in ALL_FEATURES:
        if df_all[feat].std() < 1e-10:
            print(f'  [WARN] {feat} has near-zero variance (useless for RF)')
            any_zero = True
    if not any_zero:
        print('  [PASS] All features have non-zero variance')

    print(f'\n[DONE] Validation complete -- {len(df_all)} processes from {len(SAMPLE_FAMILIES)} families')


if __name__ == '__main__':
    main()
