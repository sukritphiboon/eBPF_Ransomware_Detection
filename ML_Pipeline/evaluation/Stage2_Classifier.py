# ML_Pipeline/Stage2_Classifier.py
# ============================================================
# TRACE Pipeline: Stage 2 Random Forest FP Filter
# ============================================================
# Flow:
#   1. Load trained Stage 1 uLSTM model
#   2. Run Stage 1 inference on LOFO train+test split
#   3. Extract Stage 2 features (8 economically-forced behavior signals)
#      -- computed live from raw parquet, NOT pre-computed --
#   4. Train Random Forest on Stage 1-flagged training processes
#   5. Evaluate combined pipeline (Stage 1 AND Stage 2) on test set
#   6. Report MDR, MBD3, Precision, Recall, F1 at each stage
# ============================================================

import os
import sys
import gc
import glob
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_DIR = '/kaggle/working/logs'
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f'stage2_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

class _Tee:
    def __init__(self, orig, fh):
        self.orig = orig
        self.fh   = fh
    def write(self, t):
        self.orig.write(t); self.orig.flush()
        self.fh.write(t);   self.fh.flush()
    def flush(self):
        self.orig.flush(); self.fh.flush()

_log_fh     = open(LOG_FILE, 'w', encoding='utf-8')
sys.stdout  = _Tee(sys.__stdout__, _log_fh)
sys.stderr  = _Tee(sys.__stderr__, _log_fh)
print(f'[LOG] {LOG_FILE}')

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_DIR        = '/kaggle/input/datasets/brokenin/dataset-final-for-ai'
STAGE1_MODEL_PATH  = '/kaggle/input/datasets/sukritphiboon/best-clear-ulstm/best_clear_ulstm.pth'
STAGE2_MODEL_PATH  = '/kaggle/input/datasets/sukritphiboon/best-clear-ulstm/stage2_rf.pkl'
UNSEEN_MALWARE     = 'BlackBasta'
DECISION_THRESHOLD = 0.30       # Stage 1 flag threshold (same as training)
MIN_EVENTS         = 10         # skip processes with fewer events

# Stage 1 architecture — must match the saved checkpoint
VOCAB_SIZE  = 1024
EMBED_DIM   = 128
HIDDEN_SIZE = 64
CHUNK_SIZE  = 200               # tokens per TBPTT step (H100 config)

# OpCode: sensor emits READ=2, WRITE=1, RENAME=5
# Remap READ: 2 -> 0 before tokenization so opcode_q distinguishes R/W
READ_OP    = 0
WRITE_OP   = 1
RENAME_OP  = 5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[SYS] Device: {DEVICE}')

# ── Stage 1 model definition (must match Colab/Tokenized_uLSTM_Model) ─────────
class Clear_uLSTM(nn.Module):
    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm      = nn.LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.dropout   = nn.Dropout(0.3)
        self.fc1       = nn.Linear(hidden_size, 32)
        self.fc2       = nn.Linear(32, 1)

    def forward(self, x, hidden=None):
        emb        = self.embedding(x)
        out, hidden= self.lstm(emb, hidden)
        last       = self.dropout(out[:, -1, :])
        logits     = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden


# ── Tokenizer (identical to Colab Cell 5) ────────────────────────────────────
def tokenize(df):
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64)

    ts      = df['Timestamp'].values
    ops     = df['OpCode'].values
    ops     = np.where(ops == 2, 0, ops)          # remap sensor READ=2 -> 0
    sizes   = df['Size (Bytes)'].values
    offsets = df['Offset (Bytes)'].fillna(0).values

    prev_ts       = np.empty_like(ts); prev_ts[0] = ts[0]; prev_ts[1:] = ts[:-1]
    lapse         = ts - prev_ts; lapse[0] = 0.0
    prev_op       = np.empty_like(ops); prev_op[0] = ops[0]; prev_op[1:] = ops[:-1]

    war = ((prev_op == READ_OP)  & (ops == WRITE_OP)).astype(np.int64)
    rar = ((prev_op == READ_OP)  & (ops == READ_OP )).astype(np.int64)
    rename_flag = (ops == RENAME_OP).astype(np.int64)

    delta_t   = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)
    size_q    = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)
    opcode_q  = np.clip(ops.astype(np.int64), 0, 1)
    op_pages  = (offsets / 4096.0).astype(np.int64)
    offset_msb= np.clip((op_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb= np.clip( op_pages       & 0x3, 0,  3).astype(np.int64)
    auxiliary = (rename_flag << 2 | war << 1 | rar).astype(np.int64) & 0x7

    t1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    t2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    out = np.empty(n * 2, dtype=np.int64)
    out[0::2] = t1; out[1::2] = t2
    np.clip(out, 0, VOCAB_SIZE - 1, out=out)
    return out


# ── Stage 2 feature extraction ────────────────────────────────────────────────
# IMPORTANT: computed live from raw events, never pre-saved to parquet
def extract_stage2_features(group: pd.DataFrame) -> dict:
    """
    Compute Stage 2 features for one process group.
    group: rows for a single Process ID, sorted by Timestamp.

    8 new features (economically forced behaviors):
      Category 1 — Size-Distribution Anomaly:
        write_size_entropy          Shannon entropy of log2-binned write sizes
        dominant_write_size_ratio   mode(write_size) count / total_writes
      Category 2 — Spatial Behavior:
        unique_files_per_event      nunique(paths) / total_events
        unique_dirs_ratio           nunique(parent_dirs) / nunique(paths)
      Category 3 — Temporal Behavior:
        write_velocity              total_writes / elapsed_time
        inter_write_cv              CV of inter-write intervals
      Category 4 — I/O Dependency Patterns:
        WaW_rate                    consecutive WRITE->WRITE pairs / total_writes
        file_ext_diversity          nunique(extensions) / nunique(paths)

    Legacy features (kept for backward comparison):
      WaR_approx, RENAME_rate, Write_ratio
    """
    n = len(group)
    if n == 0:
        return None

    ops   = group['OpCode'].values
    paths = group['Path Name'].fillna('').values if 'Path Name' in group.columns else np.full(n, '')

    # ── Legacy features (backward compat) ────────────────────────────────────
    write_ratio  = float((ops == WRITE_OP).sum()) / n
    rename_rate  = float((ops == RENAME_OP).sum()) / n

    war_count = 0
    for i in range(1, n):
        if ops[i] == WRITE_OP and ops[i - 1] == READ_OP and paths[i] == paths[i - 1] and paths[i] != '':
            war_count += 1
    war_approx = float(war_count) / n

    # ── Feature 1: write_size_entropy ────────────────────────────────────────
    write_mask = (ops == WRITE_OP)
    writes_sz = group.loc[write_mask, 'Size (Bytes)'].values if 'Size (Bytes)' in group.columns else np.array([])
    if len(writes_sz) > 0:
        bins = np.clip(np.floor(np.log2(writes_sz.astype(np.float64) + 1.0)), 0, 15).astype(int)
        counts = np.bincount(bins, minlength=16)
        probs = counts[counts > 0] / counts.sum()
        write_size_entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        write_size_entropy = 0.0

    # ── Feature 2: dominant_write_size_ratio ─────────────────────────────────
    if len(writes_sz) > 0:
        mode_count = int(pd.Series(writes_sz).value_counts().iloc[0])
        dominant_write_size_ratio = float(mode_count) / len(writes_sz)
    else:
        dominant_write_size_ratio = 0.0

    # ── Feature 3: unique_files_per_event ────────────────────────────────────
    valid_paths = pd.Series(paths)
    valid_paths = valid_paths[valid_paths != '']
    unique_files_per_event = float(valid_paths.nunique()) / n if len(valid_paths) > 0 else 0.0

    # ── Feature 4: unique_dirs_ratio ─────────────────────────────────────────
    if valid_paths.nunique() > 0:
        dirs = valid_paths.apply(lambda p: '/'.join(p.split('/')[:-1]))
        unique_dirs_ratio = float(dirs.nunique()) / valid_paths.nunique()
    else:
        unique_dirs_ratio = 0.0

    # ── Feature 5: write_velocity ────────────────────────────────────────────
    total_writes = int(write_mask.sum())
    if total_writes > 0:
        ts = group['Timestamp'].values.astype(np.float64)
        elapsed = ts[-1] - ts[0] + 1e-9
        write_velocity = float(total_writes) / elapsed
    else:
        write_velocity = 0.0

    # ── Feature 6: inter_write_cv ────────────────────────────────────────────
    write_ts = group.loc[write_mask, 'Timestamp'].values.astype(np.float64)
    if len(write_ts) > 1:
        intervals = np.diff(write_ts)
        mean_int = intervals.mean()
        inter_write_cv = float(intervals.std() / mean_int) if mean_int > 0 else 0.0
    else:
        inter_write_cv = 0.0

    # ── Feature 7: WaW_rate ──────────────────────────────────────────────────
    if total_writes > 1:
        waw_count = int(((ops[1:] == WRITE_OP) & (ops[:-1] == WRITE_OP)).sum())
        waw_rate = float(waw_count) / total_writes
    else:
        waw_rate = 0.0

    # ── Feature 8: file_ext_diversity ────────────────────────────────────────
    if valid_paths.nunique() > 0:
        exts = valid_paths.apply(lambda p: os.path.splitext(p)[1].lower())
        exts = exts[exts != '']
        file_ext_diversity = float(exts.nunique()) / valid_paths.nunique() if len(exts) > 0 else 0.0
    else:
        file_ext_diversity = 0.0

    return {
        # New 8 features
        'write_size_entropy':        write_size_entropy,
        'dominant_write_size_ratio': dominant_write_size_ratio,
        'unique_files_per_event':    unique_files_per_event,
        'unique_dirs_ratio':         unique_dirs_ratio,
        'write_velocity':            write_velocity,
        'inter_write_cv':            inter_write_cv,
        'WaW_rate':                  waw_rate,
        'file_ext_diversity':        file_ext_diversity,
        # Legacy 3 features (backward comparison)
        'WaR_approx':  war_approx,
        'RENAME_rate': rename_rate,
        'Write_ratio': write_ratio,
    }


# ── Stage 1 inference: score all processes in file_list ──────────────────────
def run_stage1(model, file_list, threshold, desc='Stage1'):
    """
    Returns list of dicts:
      { filepath, pid, s1_prob, s1_flag, label }
    """
    model.eval()
    results = []
    COLS = ['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Offset (Bytes)', 'Label']

    for fp in tqdm(file_list, desc=desc):
        try:
            df = pd.read_parquet(fp, columns=COLS)
            df = df.sort_values(['Process ID', 'Timestamp'])

            for pid, grp in df.groupby('Process ID'):
                if len(grp) < MIN_EVENTS:
                    continue
                label = 1 if grp['Label'].max() > 0 else 0

                tokens_cpu = torch.tensor(tokenize(grp), dtype=torch.long).unsqueeze(0)
                hidden = None
                final_prob = 0.0

                with torch.no_grad():
                    for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                        chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(DEVICE)
                        if chunk.shape[1] == 0:
                            break
                        logits, hidden = model(chunk, hidden)
                        hidden = (hidden[0].detach(), hidden[1].detach())
                        final_prob = torch.sigmoid(logits).item()

                results.append({
                    'filepath': fp,
                    'pid':      pid,
                    's1_prob':  final_prob,
                    's1_flag':  int(final_prob >= threshold),
                    'label':    label,
                })

            del df; gc.collect()
        except Exception as e:
            print(f'  [WARN] skip {os.path.basename(fp)}: {e}')

    return results


# ── Stage 2 feature extraction for a list of (filepath, pid) ─────────────────
def build_stage2_features(records):
    """
    records: list of dicts with filepath, pid, label (from run_stage1 results)
    Returns DataFrame with WaR_approx, RENAME_rate, Write_ratio, label
    """
    COLS = ['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)',
            'Offset (Bytes)', 'Label', 'Path Name']

    # Group by file to minimise re-reads
    file_to_pids = {}
    pid_to_label = {}
    for r in records:
        file_to_pids.setdefault(r['filepath'], []).append(r['pid'])
        pid_to_label[(r['filepath'], r['pid'])] = r['label']

    rows = []
    for fp, pids in tqdm(file_to_pids.items(), desc='Stage2 features'):
        try:
            avail = []
            for c in COLS:
                try:
                    pd.read_parquet(fp, columns=[c])
                    avail.append(c)
                except Exception:
                    pass
            df = pd.read_parquet(fp, columns=avail)
            pid_set = set(pids)
            df = df[df['Process ID'].isin(pid_set)].sort_values(['Process ID', 'Timestamp'])

            for pid, grp in df.groupby('Process ID'):
                feats = extract_stage2_features(grp)
                if feats is None:
                    continue
                feats['label'] = pid_to_label.get((fp, pid), 0)
                rows.append(feats)

            del df; gc.collect()
        except Exception as e:
            print(f'  [WARN] features skip {os.path.basename(fp)}: {e}')

    return pd.DataFrame(rows)


# ── Metrics helpers ───────────────────────────────────────────────────────────
STAGE2_FEATURES = [
    'write_size_entropy', 'dominant_write_size_ratio',
    'unique_files_per_event', 'unique_dirs_ratio',
    'write_velocity', 'inter_write_cv',
    'WaW_rate', 'file_ext_diversity',
]

LEGACY_FEATURES = ['WaR_approx', 'RENAME_rate', 'Write_ratio']

def eval_stage1_only(s1_results):
    y_true = [r['label']   for r in s1_results]
    y_pred = [r['s1_flag'] for r in s1_results]
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    fn  = sum(1 for t, p_ in zip(y_true, y_pred) if t == 1 and p_ == 0)
    tp  = sum(1 for t, p_ in zip(y_true, y_pred) if t == 1 and p_ == 1)
    mdr = fn / max(tp + fn, 1) * 100
    print(f'[Stage1] Precision={p:.4f}  Recall={r:.4f}  F1={f1:.4f}  MDR={mdr:.1f}%')
    print(f'         TP={tp}  FN={fn}  FP={sum(1 for t,p_ in zip(y_true,y_pred) if t==0 and p_==1)}')
    return mdr


def eval_combined(s1_results, rf_model):
    """
    Combined prediction: flag only if Stage1 AND Stage2 both agree.
    """
    flagged = [r for r in s1_results if r['s1_flag'] == 1]
    if not flagged:
        print('[WARN] Stage 1 flagged 0 processes — nothing for Stage 2')
        return

    df_feat = build_stage2_features(flagged)
    if df_feat.empty:
        print('[WARN] Feature extraction returned empty')
        return

    X = df_feat[STAGE2_FEATURES]
    y_true_flagged = df_feat['label'].tolist()
    y_s2 = rf_model.predict(X)

    # Map back to full test set: unflagged = pred 0
    pid_to_s2 = {i: int(y_s2[i]) for i in range(len(y_s2))}

    y_true_all  = [r['label']   for r in s1_results]
    y_pred_comb = []
    fi = 0
    for r in s1_results:
        if r['s1_flag'] == 1:
            y_pred_comb.append(pid_to_s2[fi])
            fi += 1
        else:
            y_pred_comb.append(0)

    p, r, f1, _ = precision_recall_fscore_support(y_true_all, y_pred_comb, average='binary', zero_division=0)
    fn  = sum(1 for t, p_ in zip(y_true_all, y_pred_comb) if t == 1 and p_ == 0)
    tp  = sum(1 for t, p_ in zip(y_true_all, y_pred_comb) if t == 1 and p_ == 1)
    fp  = sum(1 for t, p_ in zip(y_true_all, y_pred_comb) if t == 0 and p_ == 1)
    mdr = fn / max(tp + fn, 1) * 100
    print(f'[Combined] Precision={p:.4f}  Recall={r:.4f}  F1={f1:.4f}  MDR={mdr:.1f}%')
    print(f'           TP={tp}  FN={fn}  FP={fp}')
    print(classification_report(y_true_all, y_pred_comb, target_names=['Benign', 'Malware']))
    return mdr


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print('=' * 60)
    print('[START] TRACE Stage 2 Classifier')
    print(f'        Unseen family : {UNSEEN_MALWARE}')
    print(f'        Stage1 model  : {STAGE1_MODEL_PATH}')
    print(f'        Stage2 output : {STAGE2_MODEL_PATH}')
    print('=' * 60)

    # ── Load Stage 1 model ────────────────────────────────────────────────────
    if not os.path.exists(STAGE1_MODEL_PATH):
        alt = os.path.join('.', 'best_clear_ulstm.pth')
        if os.path.exists(alt):
            stage1_path = alt
            print(f'[WARN] models/ not found, using {alt}')
        else:
            print(f'[ERR] Stage 1 model not found: {STAGE1_MODEL_PATH}')
            print('      Run Colab training first to produce best_clear_ulstm.pth')
            sys.exit(1)
    else:
        stage1_path = STAGE1_MODEL_PATH

    ckpt  = torch.load(stage1_path, map_location=DEVICE)
    s1cfg = ckpt.get('config', {})
    s1_model = Clear_uLSTM(
        vocab_size  = s1cfg.get('vocab_size',   VOCAB_SIZE),
        embed_dim   = s1cfg.get('embed_dim',    EMBED_DIM),
        hidden_size = s1cfg.get('hidden_size',  HIDDEN_SIZE),
    ).to(DEVICE)
    s1_model.load_state_dict(ckpt['model_state'])
    s1_model.eval()
    print(f'[OK] Stage 1 loaded — epoch {ckpt.get("epoch","?")}  '
          f'val_loss={ckpt.get("val_loss", float("nan")):.4f}')

    # ── LOFO file split (same logic as Colab Cell 9) ──────────────────────────
    SKIP = ['process_tree', 'biosnoop_block_io']
    all_files = sorted(glob.glob(os.path.join(DATASET_DIR, '**', '*.parquet'), recursive=True))
    all_files = [f for f in all_files if not any(s in os.path.basename(f) for s in SKIP)]
    print(f'[DIR] {len(all_files)} parquet files found')

    benign_files  = [f for f in all_files if any(k in f for k in ('Benign', 'benign', 'balanced'))]
    unseen_files  = [f for f in all_files if UNSEEN_MALWARE in f]
    known_malware = [f for f in all_files if f not in benign_files and f not in unseen_files]

    b_train, b_test = train_test_split(benign_files, test_size=0.2, random_state=42)
    train_files = b_train + known_malware
    test_files  = b_test  + unseen_files

    print(f'[DIR] Train: {len(b_train)} benign + {len(known_malware)} known = {len(train_files)}')
    print(f'[DIR] Test : {len(b_test)} benign + {len(unseen_files)} unseen = {len(test_files)}')

    # ── Stage 1 inference on train set ───────────────────────────────────────
    print('\n[SUB] Running Stage 1 on TRAIN set...')
    train_s1 = run_stage1(s1_model, train_files, DECISION_THRESHOLD, desc='S1-Train')
    flagged_train = [r for r in train_s1 if r['s1_flag'] == 1]
    print(f'[BAL] Train: {len(train_s1)} processes | Stage1 flagged: {len(flagged_train)}')

    # ── Stage 1 inference on test set ─────────────────────────────────────────
    print('\n[SUB] Running Stage 1 on TEST set...')
    test_s1 = run_stage1(s1_model, test_files, DECISION_THRESHOLD, desc='S1-Test')
    print(f'[BAL] Test : {len(test_s1)} processes | Stage1 flagged: {sum(r["s1_flag"] for r in test_s1)}')

    print('\n--- Stage 1 Only (Test set) ---')
    eval_stage1_only(test_s1)

    # ── Extract Stage 2 features for flagged TRAIN processes ─────────────────
    print('\n[SUB] Extracting Stage 2 features (train flagged)...')
    df_train_s2 = build_stage2_features(flagged_train)
    if df_train_s2.empty:
        print('[ERR] No Stage 2 features extracted — check dataset path')
        sys.exit(1)

    n_b = (df_train_s2['label'] == 0).sum()
    n_m = (df_train_s2['label'] == 1).sum()
    print(f'[BAL] Stage2 train: {len(df_train_s2)} samples | Benign={n_b}  Malware={n_m}')

    if n_b == 0 or n_m == 0:
        print('[WARN] One class missing in Stage 2 train — lower DECISION_THRESHOLD or check data')
        print('       Skipping Stage 2 training')
        sys.exit(0)

    # ── Train Random Forest ───────────────────────────────────────────────────
    X_train = df_train_s2[STAGE2_FEATURES]
    y_train = df_train_s2['label']

    print('\n[SUB] Training Stage 2 Random Forest...')
    rf = RandomForestClassifier(
        n_estimators = 100,
        max_depth    = None,
        min_samples_leaf = 2,
        random_state = 42,
        n_jobs       = -1,
        class_weight = 'balanced',
    )
    rf.fit(X_train, y_train)
    print('[OK] Random Forest trained')

    # Feature importance
    imp = pd.DataFrame({
        'Feature':    STAGE2_FEATURES,
        'Importance': rf.feature_importances_,
    }).sort_values('Importance', ascending=False)
    print('\n[LOG] Feature Importances:')
    for _, row in imp.iterrows():
        print(f'  {row["Feature"]:<15} {row["Importance"]*100:.1f}%')

    # ── Save Stage 2 model ────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(STAGE2_MODEL_PATH), exist_ok=True)
    joblib.dump(rf, STAGE2_MODEL_PATH)
    print(f'\n[SAVE] Stage 2 model saved: {STAGE2_MODEL_PATH}')

    # ── Evaluate combined pipeline on TEST set ────────────────────────────────
    print('\n--- Combined Pipeline (Stage 1 + Stage 2) on Test set ---')
    eval_combined(test_s1, rf)

    print('\n[DONE] Stage 2 training complete')
    print(f'[LOG]  Full log: {LOG_FILE}')


if __name__ == '__main__':
    main()
