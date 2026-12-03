# ML_Pipeline/train_ood_clear.py
# ============================================================
# TRACE: 3-Group OOD Evaluation (v5 — per-process gradient)
# (Implements CLEAR Paper Section 6 Methodology)
# ============================================================
# v5 changes vs v4:
#   - ROOT CAUSE FIX: replace per-chunk optimizer.step() with per-process
#     gradient accumulation (one step per process, normalized by n_chunks).
#     v3/v4 collapsed because per-chunk updates gave malware 23x more
#     gradient steps than benign (long sequences = more chunks = more updates).
#     With GRAD_CLIP=1.0, each step has bounded magnitude, so the imbalance
#     was purely determined by update COUNT, causing "predict all malware."
#   - MAX_BENIGN_PROCS 5000, pos_weight cap 3.0 (retained from v4)
# v4 changes vs v3:
#   - MAX_BENIGN_PROCS 1000 -> 5000, pos_weight cap 5.0 -> 3.0
#   - Val-set benign cap, per-epoch [DIAG] collapse detection
# v3 changes vs v2:
#   - Pre-tokenize all processes ONCE, cache in memory
#   - Eliminates repeated parquet I/O per epoch (was 30+ reads)
#   - CHUNK_SIZE=200 (halves forward passes vs 100)
#   - EPOCHS=5, PATIENCE=2 (sufficient for convergence)
#   - Target: < 6 hours on Kaggle P100
# ============================================================
# Methodology:
#   1. Divide 10 ransomware families into 3 groups
#   2. For each of 3 runs:
#      - Mix 2 groups -> split 50/50 into train + ID test
#      - 3rd group = OOD test
#      - Benign files: fixed 80/20 train/test across all runs
#   3. Train uLSTM model for each run
#   4. Evaluate on both ID test and OOD test
#   5. Report MDR, MBD3, AUC for ID vs OOD (cf. CLEAR Figure 4)
#
# Output:
#   - ML_Pipeline/logs/ood_clear_results_<timestamp>.json
#   - models/ood_run{1,2,3}_best.pth
# ============================================================

import os
import sys
import gc
import glob
import json
import random
import time
import warnings
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ── Notebook vs script detection ─────────────────────────────────────────────
try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()

# ── Logging (use /kaggle/working on Kaggle, local logs/ otherwise) ────────────
if os.path.isdir('/kaggle/working'):
    LOG_DIR = '/kaggle/working'
else:
    LOG_DIR = os.path.join(_SCRIPT_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
TS = datetime.now().strftime('%Y%m%d_%H%M%S')
LOG_FILE = os.path.join(LOG_DIR, f'ood_clear_{TS}.log')
RESULTS_FILE = os.path.join(LOG_DIR, f'ood_clear_results_{TS}.json')

class _Tee:
    def __init__(self, orig, fh):
        self.orig = orig; self.fh = fh
    def write(self, t):
        self.orig.write(t); self.orig.flush()
        self.fh.write(t); self.fh.flush()
    def flush(self):
        self.orig.flush(); self.fh.flush()

_log_fh = open(LOG_FILE, 'w', encoding='utf-8')
_orig_stdout = sys.stdout
_orig_stderr = sys.stderr
sys.stdout = _Tee(_orig_stdout, _log_fh)
sys.stderr = _Tee(_orig_stderr, _log_fh)
print(f'[LOG] {LOG_FILE}')

# ── Auto-detect dataset path ─────────────────────────────────────────────────
DATASET_DIR = './dataset_final_for_ai'
for candidate in [
    '/kaggle/input/data-set-final',
    '/kaggle/input/datasets/brokenin/data-set-final',
    '/kaggle/input/datasets/brokenin/dataset-final-for-ai',
    '/kaggle/input/dataset-final-for-ai',
    '/kaggle/input/dataset_final_for_ai',
    '/content/drive/MyDrive/dataset_final_for_ai',
]:
    if os.path.isdir(candidate):
        DATASET_DIR = candidate
        break
else:
    kaggle_root = '/kaggle/input'
    if os.path.isdir(kaggle_root):
        for entry in os.listdir(kaggle_root):
            d = os.path.join(kaggle_root, entry)
            if os.path.isdir(d) and glob.glob(os.path.join(d, '**', '*.parquet'), recursive=True):
                DATASET_DIR = d
                print(f'[SYS] Auto-detected Kaggle dataset: {d}')
                break

MODEL_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Configuration ─────────────────────────────────────────────────────────────
GROUPS = {
    'G1': ['Akira', 'BlackBasta', 'Guunra', 'HelloKitty'],
    'G2': ['IceFire', 'Lockbit', 'Monti'],
    'G3': ['Nitrogen', 'RansomEXX', 'Sodinokibi'],
}
ALL_FAMILIES = [f for g in GROUPS.values() for f in g]

RUNS = [
    {'train': ['G1', 'G2'], 'ood': 'G3'},
    {'train': ['G1', 'G3'], 'ood': 'G2'},
    {'train': ['G2', 'G3'], 'ood': 'G1'},
]

# Model hyperparameters
VOCAB_SIZE         = 1024
EMBED_DIM          = 128
HIDDEN_SIZE        = 64
CHUNK_SIZE         = 200    # events per TBPTT step (= 400 tokens) — doubled from v2
DROPOUT            = 0.3
LR                 = 0.001
GRAD_CLIP          = 1.0
EPOCHS             = 5      # reduced from 10 — converges by epoch 2-3
PATIENCE           = 2      # reduced from 3
DECISION_THRESHOLD = 0.30
MAX_BENIGN_PROCS   = 5000   # v4: was 1000 — caused collapse (10:1 ratio)
MIN_EVENTS         = 10
LR_FACTOR          = 0.5
LR_PATIENCE        = 1
VAL_BENIGN_CAP     = 5000   # v4: cap benign in validation too

# OpCode: sensor emits READ=2, WRITE=1, RENAME=5
# Remap READ: 2 -> 0 before tokenization so opcode_q distinguishes R/W
READ_OP   = 0
WRITE_OP  = 1
RENAME_OP = 5

DEVICE = torch.device('cpu')
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability()
    if cap[0] >= 7:  # sm_70+ required (P100=sm_60 not supported by PyTorch 2.x)
        try:
            torch.tensor([1.0]).cuda()
            DEVICE = torch.device('cuda')
        except Exception as e:
            print(f'[WARN] CUDA smoke test failed: {e}, using CPU')
    else:
        print(f'[WARN] GPU sm_{cap[0]}{cap[1]} < sm_70 -- falling back to CPU')
print(f'[SYS] Device: {DEVICE}')
print(f'[SYS] Dataset: {DATASET_DIR}')
print(f'[SYS] CHUNK_SIZE={CHUNK_SIZE} EPOCHS={EPOCHS} PATIENCE={PATIENCE}')


# ── Model definition ─────────────────────────────────────────────────────────
class Clear_uLSTM(nn.Module):
    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm      = nn.LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.dropout   = nn.Dropout(DROPOUT)
        self.fc1       = nn.Linear(hidden_size, 32)
        self.fc2       = nn.Linear(32, 1)

    def forward(self, x, hidden=None):
        emb         = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        last        = self.dropout(out[:, -1, :])
        logits      = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden


# ── Tokenizer ────────────────────────────────────────────────────────────────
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

    war         = ((prev_op == READ_OP)  & (ops == WRITE_OP)).astype(np.int64)
    rar         = ((prev_op == READ_OP)  & (ops == READ_OP )).astype(np.int64)
    rename_flag = (ops == RENAME_OP).astype(np.int64)

    delta_t    = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)
    size_q     = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)
    opcode_q   = np.clip(ops.astype(np.int64), 0, 1)
    op_pages   = (offsets / 4096.0).astype(np.int64)
    offset_msb = np.clip((op_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip( op_pages       & 0x3, 0,  3).astype(np.int64)
    auxiliary  = (rename_flag << 2 | war << 1 | rar).astype(np.int64) & 0x7

    t1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    t2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    out = np.empty(n * 2, dtype=np.int64)
    out[0::2] = t1; out[1::2] = t2
    np.clip(out, 0, VOCAB_SIZE - 1, out=out)
    return out


# ── File discovery ───────────────────────────────────────────────────────────
SKIP_NAMES = ['process_tree', 'biosnoop_block_io']
COLS = ['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Offset (Bytes)', 'Label']

def discover_files():
    all_files = sorted(glob.glob(
        os.path.join(DATASET_DIR, '**', '*.parquet'), recursive=True
    ))
    all_files = [f for f in all_files
                 if not any(s in os.path.basename(f) for s in SKIP_NAMES)]

    benign_set = set()
    family_files = defaultdict(list)

    for f in all_files:
        if any(k in f for k in ('Benign', 'benign', 'balanced')):
            benign_set.add(f)
        else:
            for fam in ALL_FAMILIES:
                if fam in f:
                    family_files[fam].append(f)
                    break

    return sorted(benign_set), dict(family_files)


# ── Pre-tokenize all processes ONCE ──────────────────────────────────────────
# Key optimization: read each parquet file exactly once, tokenize every process,
# store {(filepath, pid): {'tokens': np.array, 'label': int, 'n_events': int,
#         'write_bytes_cumsum': np.array}}
# This eliminates repeated I/O across 3 runs x N epochs.

def pretokenize_all(file_list):
    """
    Pre-tokenize all processes from file_list.
    Returns:
      cache: dict of (filepath, pid) -> {
          'tokens': np.ndarray (int64),
          'label': int,
          'n_events': int,
          'write_bytes_cumsum': np.ndarray (for MBD3 computation)
      }
      file_meta: dict of filepath -> {'n_benign': int, 'n_malware': int}
    """
    cache = {}
    file_meta = {}

    for fp in tqdm(file_list, desc='Pre-tokenize'):
        try:
            df = pd.read_parquet(fp, columns=COLS)
            df = df.sort_values(['Process ID', 'Timestamp'])
            n_b = 0
            n_m = 0

            for pid, grp in df.groupby('Process ID'):
                if len(grp) < MIN_EVENTS:
                    continue

                label = 1 if grp['Label'].max() > 0 else 0
                tokens = tokenize(grp)

                # Pre-compute write bytes cumulative sum for MBD3
                is_write = (grp['OpCode'].values == WRITE_OP)
                write_sizes = np.where(is_write, grp['Size (Bytes)'].values, 0)
                write_cumsum = np.cumsum(write_sizes)

                cache[(fp, pid)] = {
                    'tokens': tokens,
                    'label': label,
                    'n_events': len(grp),
                    'write_bytes_cumsum': write_cumsum,
                }

                if label == 0:
                    n_b += 1
                else:
                    n_m += 1

            file_meta[fp] = {'n_benign': n_b, 'n_malware': n_m}
            del df; gc.collect()
        except Exception as e:
            print(f'  [WARN] pretokenize skip {os.path.basename(fp)}: {e}')
            file_meta[fp] = {'n_benign': 0, 'n_malware': 0}

    return cache, file_meta


def get_proc_keys(file_list, cache):
    """Get all cached (filepath, pid) keys that belong to file_list."""
    file_set = set(file_list)
    return [k for k in cache if k[0] in file_set]


# ── Training epoch (from pre-tokenized cache) ───────────────────────────────
# v5: Per-process gradient accumulation.
# Instead of optimizer.step() per chunk (which gives long processes more
# weight updates), we accumulate gradients across all chunks and step ONCE
# per process. Each chunk's loss is divided by n_chunks so that every
# process contributes equal gradient magnitude regardless of length.
def train_epoch(model, proc_keys, cache, optimizer, criterion):
    model.train()
    total_loss = 0.0
    n_procs    = 0
    benign_cnt = 0
    mal_cnt    = 0

    shuffled = list(proc_keys)
    random.shuffle(shuffled)

    t_epoch = time.time()
    for proc_idx, key in enumerate(shuffled):
        entry = cache[key]
        label = entry['label']

        if label == 0:
            if benign_cnt >= MAX_BENIGN_PROCS:
                continue
            benign_cnt += 1
        else:
            mal_cnt += 1

        tokens_cpu = torch.tensor(entry['tokens'], dtype=torch.long).unsqueeze(0)
        target     = torch.tensor([float(label)], device=DEVICE)
        hidden     = None
        proc_loss  = 0.0

        # Pre-compute total chunks for gradient normalization
        seq_len   = tokens_cpu.shape[1]
        n_chunks  = max(1, (seq_len + CHUNK_SIZE * 2 - 1) // (CHUNK_SIZE * 2))

        # v5: zero_grad ONCE before the process, step ONCE after
        optimizer.zero_grad()

        for start in range(0, seq_len, CHUNK_SIZE * 2):
            chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(DEVICE)
            if chunk.shape[1] == 0:
                break

            logits, hidden = model(chunk, hidden)
            loss = criterion(logits, target) / n_chunks   # normalize
            loss.backward()                                # accumulate grads
            hidden = (hidden[0].detach(), hidden[1].detach())

            proc_loss += loss.item()

        # v5: ONE update per process (process-balanced)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += proc_loss
        n_procs    += 1

        # Progress log every 500 processes
        if n_procs % 500 == 0:
            elapsed = time.time() - t_epoch
            rate = n_procs / elapsed if elapsed > 0 else 0
            avg_so_far = total_loss / n_procs
            est_total = min(benign_cnt + mal_cnt + (MAX_BENIGN_PROCS - benign_cnt if label == 0 else 0),
                            len(shuffled))
            print(f'    [PROG] {n_procs} procs ({benign_cnt}B+{mal_cnt}M) '
                  f'loss={avg_so_far:.4f} {rate:.1f} proc/s '
                  f'elapsed={elapsed:.0f}s', flush=True)

    avg_loss = total_loss / max(n_procs, 1)
    return avg_loss, n_procs, benign_cnt, mal_cnt


# ── Per-epoch collapse diagnostic (v4) ───────────────────────────────────────
def epoch_diag(model, proc_keys, cache, max_sample=200):
    """Quick probe: sample benign+malware probs to detect collapse early."""
    model.eval()
    ben_probs = []
    mal_probs = []
    ben_seen = 0
    mal_seen = 0

    with torch.no_grad():
        for key in proc_keys:
            entry = cache[key]
            label = entry['label']
            if label == 0:
                if ben_seen >= max_sample:
                    continue
                ben_seen += 1
            else:
                if mal_seen >= max_sample:
                    continue
                mal_seen += 1

            tokens_cpu = torch.tensor(entry['tokens'], dtype=torch.long).unsqueeze(0)
            hidden = None
            last_prob = 0.5

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(DEVICE)
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
                last_prob = torch.sigmoid(logits).item()

            if label == 0:
                ben_probs.append(last_prob)
            else:
                mal_probs.append(last_prob)

            if ben_seen >= max_sample and mal_seen >= max_sample:
                break

    bp = np.array(ben_probs) if ben_probs else np.array([0.0])
    mp = np.array(mal_probs) if mal_probs else np.array([0.0])
    collapsed = bp.mean() > 0.8 and mp.mean() > 0.8
    tag = '[WARN] COLLAPSE' if collapsed else '[DIAG]'
    print(f'    {tag} Benign(n={len(bp)}): mean={bp.mean():.4f} med={np.median(bp):.4f} | '
          f'Malware(n={len(mp)}): mean={mp.mean():.4f} med={np.median(mp):.4f}')
    return collapsed


# ── Validation epoch (from pre-tokenized cache) ─────────────────────────────
def validate_epoch(model, proc_keys, cache, criterion):
    model.eval()
    total_loss = 0.0
    n_procs    = 0
    benign_cnt = 0

    with torch.no_grad():
        for key in proc_keys:
            entry = cache[key]
            label = entry['label']

            if label == 0:
                if benign_cnt >= VAL_BENIGN_CAP:
                    continue
                benign_cnt += 1

            tokens_cpu = torch.tensor(entry['tokens'], dtype=torch.long).unsqueeze(0)
            target     = torch.tensor([float(label)], device=DEVICE)
            hidden     = None
            proc_loss  = 0.0
            n_chunks   = 0

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(DEVICE)
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                loss = criterion(logits, target)
                hidden = (hidden[0].detach(), hidden[1].detach())
                proc_loss += loss.item()
                n_chunks  += 1

            if n_chunks > 0:
                total_loss += proc_loss / n_chunks
                n_procs    += 1

    avg_loss = total_loss / max(n_procs, 1)
    return avg_loss


# ── Full evaluation with MDR, MBD3, AUC ─────────────────────────────────────
def evaluate_full(model, proc_keys, cache, threshold=DECISION_THRESHOLD):
    """
    Streaming evaluation from pre-tokenized cache.
    """
    model.eval()
    results = []

    with torch.no_grad():
        for key in tqdm(proc_keys, desc='Eval', leave=False):
            entry = cache[key]
            label = entry['label']

            tokens_cpu = torch.tensor(entry['tokens'], dtype=torch.long).unsqueeze(0)
            hidden = None
            max_prob = 0.0
            first_alert_chunk = -1
            chunk_idx = 0
            events_at_alert = -1

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(DEVICE)
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
                prob = torch.sigmoid(logits).item()

                events_in_chunk = chunk.shape[1] // 2

                if prob > max_prob:
                    max_prob = prob
                if prob >= threshold and first_alert_chunk < 0:
                    # events processed so far (including this chunk)
                    events_at_alert = (start // 2) + events_in_chunk

                chunk_idx += 1

            # MBD3: write bytes before first alert
            mbd3_bytes = None
            if label == 1 and events_at_alert >= 0:
                cumsum = entry['write_bytes_cumsum']
                idx = min(events_at_alert, len(cumsum)) - 1
                mbd3_bytes = int(cumsum[idx]) if idx >= 0 else 0

            results.append({
                'label':      label,
                'max_prob':   max_prob,
                'flagged':    int(max_prob >= threshold),
                'mbd3_bytes': mbd3_bytes,
            })

    if not results:
        return {k: None for k in
                ['MDR','MBD3_KB','AUC','Recall','Precision','F1','TP','FN','FP','TN']}

    y_true = [r['label']   for r in results]
    y_pred = [r['flagged'] for r in results]
    y_prob = [r['max_prob'] for r in results]

    # ── Probability distribution diagnostics ──────────────────────────────
    ben_probs = [p for t, p in zip(y_true, y_prob) if t == 0]
    mal_probs = [p for t, p in zip(y_true, y_prob) if t == 1]
    if ben_probs:
        bp = np.array(ben_probs)
        print(f'    [DIAG] Benign  probs: n={len(bp):,}  '
              f'mean={bp.mean():.4f}  median={np.median(bp):.4f}  '
              f'std={bp.std():.4f}  min={bp.min():.4f}  max={bp.max():.4f}  '
              f'above_thr={int((bp >= threshold).sum()):,}/{len(bp):,}')
    if mal_probs:
        mp = np.array(mal_probs)
        print(f'    [DIAG] Malware probs: n={len(mp):,}  '
              f'mean={mp.mean():.4f}  median={np.median(mp):.4f}  '
              f'std={mp.std():.4f}  min={mp.min():.4f}  max={mp.max():.4f}  '
              f'above_thr={int((mp >= threshold).sum()):,}/{len(mp):,}')

    tp  = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn  = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    fp_ = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn  = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    mdr = fn / max(tp + fn, 1) * 100

    mbd3_vals = [r['mbd3_bytes'] for r in results
                 if r['label'] == 1 and r['mbd3_bytes'] is not None]
    mbd3_kb = round(np.percentile(mbd3_vals, 75) / 1024, 1) if mbd3_vals else None

    try:
        auc = round(roc_auc_score(y_true, y_prob), 4)
    except ValueError:
        auc = None

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )

    return {
        'MDR':       round(mdr, 2),
        'MBD3_KB':   mbd3_kb,
        'AUC':       auc,
        'Recall':    round(float(rec), 4),
        'Precision': round(float(prec), 4),
        'F1':        round(float(f1), 4),
        'TP': tp, 'FN': fn, 'FP': fp_, 'TN': tn,
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    t_start = time.time()
    print('=' * 60)
    print('[START] TRACE 3-Group OOD Evaluation (v5 — per-process gradient)')
    print('        Method : CLEAR Paper Section 6')
    print('        Optim  : pre-tokenize, CHUNK=200, EPOCHS=5')
    print(f'        Fix    : per-process grad accum (1 step/proc), '
          f'MAX_BENIGN={MAX_BENIGN_PROCS}, pw_cap=3.0')
    for gname, fams in GROUPS.items():
        print(f'        {gname}: {fams}')
    print('=' * 60)

    # ── 1. Discover files ────────────────────────────────────────────────────
    benign_files, family_files = discover_files()
    print(f'\n[DIR] Benign files: {len(benign_files)}')
    for fam in ALL_FAMILIES:
        print(f'[DIR]   {fam}: {len(family_files.get(fam, []))} files')

    # ── 2. Fixed benign split (same across all runs) ──────────────────────────
    b_train, b_test = train_test_split(benign_files, test_size=0.2, random_state=42)
    print(f'\n[BAL] Benign: {len(b_train)} train / {len(b_test)} test (fixed)')

    # ── 3. Pre-tokenize ALL files once ────────────────────────────────────────
    all_data_files = sorted(set(
        benign_files + [f for files in family_files.values() for f in files]
    ))
    print(f'\n[SUB] Pre-tokenizing {len(all_data_files)} files (one-time cost)...')
    t_tok = time.time()
    cache, file_meta = pretokenize_all(all_data_files)
    tok_min = (time.time() - t_tok) / 60
    total_procs = len(cache)
    total_b = sum(1 for v in cache.values() if v['label'] == 0)
    total_m = sum(1 for v in cache.values() if v['label'] == 1)
    total_tokens = sum(len(v['tokens']) for v in cache.values())
    print(f'[OK] Pre-tokenized {total_procs:,} processes '
          f'({total_b:,} benign + {total_m:,} malware) in {tok_min:.1f} min')
    print(f'     Total tokens: {total_tokens:,} ({total_tokens * 8 / 1024**2:.0f} MB)')

    # ── 4. Run 3 folds ──────────────────────────────────────────────────────
    all_run_results = []

    for run_idx, run_cfg in enumerate(RUNS):
        run_name         = f'Run{run_idx + 1}'
        ood_group_name   = run_cfg['ood']
        train_group_names = run_cfg['train']
        train_families   = [f for g in train_group_names for f in GROUPS[g]]
        ood_families     = GROUPS[ood_group_name]

        print(f'\n{"=" * 60}')
        print(f'[{run_name}] Train: {train_group_names} ({train_families})')
        print(f'         OOD  : {ood_group_name} ({ood_families})')
        print('=' * 60)

        # Gather malware files per split
        train_malware_all = [f for fam in train_families
                             for f in family_files.get(fam, [])]
        ood_malware = [f for fam in ood_families
                       for f in family_files.get(fam, [])]

        # Split training-group malware 50/50 -> train + ID test
        m_train, m_id_test = train_test_split(
            train_malware_all, test_size=0.5, random_state=42
        )

        train_files    = b_train + m_train
        id_test_files  = b_test  + m_id_test
        ood_test_files = b_test  + ood_malware

        # Get process keys from cache
        train_keys    = get_proc_keys(train_files, cache)
        id_test_keys  = get_proc_keys(id_test_files, cache)
        ood_test_keys = get_proc_keys(ood_test_files, cache)

        print(f'[DIR] Train: {len(b_train)} benign + {len(m_train)} malware files '
              f'= {len(train_keys)} procs')
        print(f'[DIR] ID   : {len(b_test)} benign + {len(m_id_test)} malware files '
              f'= {len(id_test_keys)} procs')
        print(f'[DIR] OOD  : {len(b_test)} benign + {len(ood_malware)} malware files '
              f'= {len(ood_test_keys)} procs')

        # Compute pos_weight
        n_b = sum(1 for k in train_keys if cache[k]['label'] == 0)
        n_m = sum(1 for k in train_keys if cache[k]['label'] == 1)
        eff_b = min(n_b, MAX_BENIGN_PROCS)
        ratio = eff_b / max(n_m, 1)
        pw    = min(max(1.0, ratio / 2.0), 3.0)   # v4: was 5.0 — too high amplified collapse
        print(f'[BAL] Benign={n_b} (cap {eff_b}) | Malware={n_m} | '
              f'pos_weight={pw:.2f}')

        # Create model + optimizer + criterion + scheduler
        model = Clear_uLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pw], device=DEVICE)
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=LR_FACTOR, patience=LR_PATIENCE
        )

        # Training with early stopping
        best_val   = float('inf')
        pat_cnt    = 0
        best_state = None
        best_epoch = 0

        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            trn_loss, n_p, n_ben, n_mal = train_epoch(
                model, train_keys, cache, optimizer, criterion
            )
            val_loss = validate_epoch(model, id_test_keys, cache, criterion)
            elapsed  = time.time() - t0

            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(val_loss)
            new_lr = optimizer.param_groups[0]['lr']

            improved = val_loss < best_val
            if improved:
                best_val   = val_loss
                pat_cnt    = 0
                best_epoch = epoch
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                pat_cnt += 1

            flag = 'SAVE' if improved else f'Patience {pat_cnt}/{PATIENCE}'
            lr_note = f'  LR {old_lr:.6f}->{new_lr:.6f}' if new_lr != old_lr else ''
            print(f'  Epoch {epoch}: train={trn_loss:.4f}  val={val_loss:.4f}  '
                  f'procs={n_p}(B{n_ben}+M{n_mal})  '
                  f'({elapsed:.0f}s) [{flag}]{lr_note}')

            # v4: per-epoch collapse check on training set sample
            epoch_diag(model, train_keys, cache, max_sample=200)

            if pat_cnt >= PATIENCE:
                print(f'  [STOP] Early stopping at epoch {epoch}')
                break

        # Load best model
        if best_state is not None:
            model.load_state_dict(best_state)

        # Save checkpoint
        ckpt_path = os.path.join(MODEL_DIR, f'ood_{run_name.lower()}_best.pth')
        torch.save({
            'model_state': best_state or model.state_dict(),
            'epoch':       best_epoch,
            'val_loss':    best_val,
            'config': {
                'vocab_size': VOCAB_SIZE, 'embed_dim': EMBED_DIM,
                'hidden_size': HIDDEN_SIZE, 'threshold': DECISION_THRESHOLD,
                'chunk_size': CHUNK_SIZE,
                'ood_group': ood_group_name,
                'train_groups': train_group_names,
            },
        }, ckpt_path)
        print(f'  [SAVE] {ckpt_path}')

        # ── Evaluate ID test ─────────────────────────────────────────────────
        print(f'\n  --- {run_name} In-Distribution (ID) test ---')
        id_metrics = evaluate_full(model, id_test_keys, cache)
        print(f'    MDR={id_metrics["MDR"]}%  MBD3={id_metrics["MBD3_KB"]} KB  '
              f'AUC={id_metrics["AUC"]}')
        print(f'    TP={id_metrics["TP"]}  FN={id_metrics["FN"]}  '
              f'FP={id_metrics["FP"]}  TN={id_metrics["TN"]}')

        # ── Evaluate OOD test ────────────────────────────────────────────────
        print(f'\n  --- {run_name} Out-of-Distribution (OOD) test ---')
        ood_metrics = evaluate_full(model, ood_test_keys, cache)
        print(f'    MDR={ood_metrics["MDR"]}%  MBD3={ood_metrics["MBD3_KB"]} KB  '
              f'AUC={ood_metrics["AUC"]}')
        print(f'    TP={ood_metrics["TP"]}  FN={ood_metrics["FN"]}  '
              f'FP={ood_metrics["FP"]}  TN={ood_metrics["TN"]}')

        all_run_results.append({
            'name':           run_name,
            'train_groups':   train_group_names,
            'ood_group':      ood_group_name,
            'train_families': train_families,
            'ood_families':   ood_families,
            'best_epoch':     best_epoch,
            'id':             id_metrics,
            'ood':            ood_metrics,
        })

        # Free model memory (cache stays — reused across runs)
        del model, optimizer, criterion, scheduler, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── 5. Average results across 3 runs ─────────────────────────────────────
    print(f'\n{"=" * 60}')
    print(f'[RESULT] Averaged across {len(all_run_results)} runs')
    print('=' * 60)

    avg = {'id': {}, 'ood': {}}
    for metric in ['MDR', 'MBD3_KB', 'AUC', 'Recall', 'Precision', 'F1']:
        for split in ['id', 'ood']:
            vals = [r[split][metric] for r in all_run_results
                    if r[split].get(metric) is not None]
            avg[split][metric] = round(float(np.mean(vals)), 4) if vals else None

    print(f'\n  {"Metric":<12} {"ID":>10} {"OOD":>10} {"Degradation":>18}')
    print(f'  {"-" * 53}')
    for metric in ['MDR', 'MBD3_KB', 'AUC']:
        id_v  = avg['id'].get(metric)
        ood_v = avg['ood'].get(metric)
        if metric == 'AUC':
            if id_v is not None and ood_v is not None and (1 - id_v) > 1e-4:
                deg = f'x{(1 - ood_v) / (1 - id_v):.2f} (1-AUC)'
            else:
                deg = 'N/A'
        else:
            if id_v is not None and ood_v is not None and id_v > 0:
                deg = f'x{ood_v / id_v:.2f}'
            elif ood_v is not None and ood_v == 0:
                deg = 'x1.00 (both 0)'
            else:
                deg = 'N/A (ID=0)'
        print(f'  {metric:<12} {str(id_v):>10} {str(ood_v):>10} {deg:>18}')

    # ── 6. Save results JSON ─────────────────────────────────────────────────
    output = {
        'methodology': 'CLEAR 3-group OOD evaluation (Paper Section 6)',
        'version': 'v5 (per-process gradient accum, BENIGN=5000, pw_cap=3.0)',
        'note': 'MDR is per-process (not per-traffic-volume as in original CLEAR)',
        'groups': {k: v for k, v in GROUPS.items()},
        'threshold': DECISION_THRESHOLD,
        'hyperparameters': {
            'vocab_size': VOCAB_SIZE, 'embed_dim': EMBED_DIM,
            'hidden_size': HIDDEN_SIZE, 'chunk_events': CHUNK_SIZE,
            'lr': LR, 'dropout': DROPOUT, 'grad_clip': GRAD_CLIP,
            'epochs': EPOCHS, 'patience': PATIENCE,
            'max_benign_procs': MAX_BENIGN_PROCS,
        },
        'runs':     all_run_results,
        'averaged': avg,
    }

    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    total_min = (time.time() - t_start) / 60
    print(f'\n[SAVE] Results: {RESULTS_FILE}')
    print(f'[LOG]  Log: {LOG_FILE}')
    print(f'[DONE] Total time: {total_min:.1f} minutes')


if __name__ == '__main__':
    main()
