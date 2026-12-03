# ============================================================
# TRACE: Eval All Families (uses pre-trained model)
# Loads best_clear_ulstm.pth and evaluates MDR/MBD3 per family
# No training -- runs in ~30-60 min on T4
# ============================================================
import os, sys, glob, gc, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, classification_report

# ── [CONFIG] ──────────────────────────────────────────────────────────────────
DATASET_PATHS = [
    '/kaggle/input/datasets/brokenin/dataset-final-for-ai/dataset_final_for_ai/dataset_final_for_ai/',
    '/kaggle/input/datasets/brokenin/dataset-new-akira-lockbit/',
]
MODEL_PATH    = '/kaggle/input/notebooks/brokenin/clear-tokenized-stateful-ulstm-kaggle-training/CLEAR_uLSTM_Results/best_clear_ulstm.pth'
RESULTS_PATH  = '/kaggle/working/eval_all_families.json'
SKIP_FILES    = ['process_tree', 'biosnoop_block_io']

VOCAB_SIZE    = 1024
EMBED_DIM     = 128
HIDDEN_SIZE   = 64
CHUNK_SIZE    = 200
DROPOUT       = 0.3
DECISION_THRESHOLD = 0.30
MAX_BENIGN    = 2000   # benign procs for per-family test (memory guard)
MAX_EVENTS_PER_PROC = 5000

EVAL_FAMILIES = [
    'BlackBasta', 'Lockbit', 'IceFire', 'Akira', 'Monti',
    'Nitrogen', 'RansomEXX', 'Sodinokibi', 'HelloKitty', 'Guunra',
]

# Auto-detect CUDA compatibility (P100=sm_60 not supported by PyTorch 2.x)
device = torch.device('cpu')
if torch.cuda.is_available():
    try:
        _cap = torch.cuda.get_device_capability(0)
        if _cap[0] >= 7:   # sm_70+ required for PyTorch 2.x
            torch.tensor([1.0]).cuda()  # smoke test
            device = torch.device('cuda')
        else:
            print(f'[WARN] GPU sm_{_cap[0]}{_cap[1]} < sm_70, falling back to CPU')
    except Exception as e:
        print(f'[WARN] CUDA init failed ({e}), falling back to CPU')
print(f'[SYS] Device: {device}')
print(f'[SYS] PyTorch: {torch.__version__}')

# CLEAR-style byte-overlap WaR/RaR
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'inference'))
from war_rar import compute_war_rar_batch

# ── [TOKENIZER] ───────────────────────────────────────────────────────────────
def preprocess_and_tokenize(df):
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64)

    timestamps = df['Timestamp'].values
    opcodes    = df['OpCode'].values
    opcodes    = np.where(opcodes == 2, 0, opcodes)   # remap sensor READ=2 -> 0
    sizes      = df['Size (Bytes)'].values
    offsets    = df['Offset (Bytes)'].fillna(0).values
    paths      = df['Path Name'].fillna('').values

    prev_ts    = np.empty_like(timestamps)
    prev_ts[0] = timestamps[0]; prev_ts[1:] = timestamps[:-1]
    lapse      = timestamps - prev_ts; lapse[0] = 0.0

    # CLEAR-style byte-overlap WaR/RaR — use precomputed columns if available
    if 'WaR_overlap' in df.columns and 'RaR_overlap' in df.columns:
        war = df['WaR_overlap'].values.astype(np.int64)
        rar = df['RaR_overlap'].values.astype(np.int64)
    else:
        war, rar = compute_war_rar_batch(opcodes, paths, offsets, sizes)
    rename_flag = (opcodes == 5).astype(np.int64)
    delta_t     = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)
    size_q      = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)
    opcode_q    = np.clip(opcodes.astype(np.int64), 0, 1)

    offset_pages = (offsets / 4096.0).astype(np.int64)
    offset_msb   = np.clip((offset_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb   = np.clip( offset_pages       & 0x3, 0,  3).astype(np.int64)
    auxiliary    = (rename_flag << 2 | war << 1 | rar).astype(np.int64) & 0x7

    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    tokens = np.empty(n * 2, dtype=np.int64)
    tokens[0::2] = token1
    tokens[1::2] = token2
    np.clip(tokens, 0, VOCAB_SIZE - 1, out=tokens)
    return tokens

# ── [MODEL] ───────────────────────────────────────────────────────────────────
class Clear_uLSTM(nn.Module):
    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm      = nn.LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.dropout   = nn.Dropout(0.3)
        self.fc1       = nn.Linear(hidden_size, 32)
        self.fc2       = nn.Linear(32, 1)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        last = self.dropout(out[:, -1, :])
        logits = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden

# ── [LOAD MODEL] ──────────────────────────────────────────────────────────────
print(f'\n[MODEL] Loading from: {MODEL_PATH}')
model = Clear_uLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE).to(device)
state = torch.load(MODEL_PATH, map_location=device, weights_only=False)
# checkpoint is a dict: {'epoch', 'model_state', 'optimizer_state', 'val_loss', 'config'}
if 'model_state' in state:
    print(f'[MODEL] Epoch={state.get("epoch")}, val_loss={state.get("val_loss"):.4f}')
    state = state['model_state']
# unwrap torch.compile prefix if present
state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
model.load_state_dict(state, strict=True)
model.eval()
print('[MODEL] Loaded OK')

# ── [LOAD FILES] ──────────────────────────────────────────────────────────────
all_files = sorted([
    f for dp in DATASET_PATHS
    for f in glob.glob(os.path.join(dp, '**', '*.parquet'), recursive=True)
])
all_files = [f for f in all_files if not any(s in os.path.basename(f) for s in SKIP_FILES)]
benign_files = [f for f in all_files if any(k in f for k in ('Benign', 'benign', 'balanced'))]
print(f'[DATA] Total files : {len(all_files)}')
print(f'[DATA] Benign files: {len(benign_files)}')

# ── [LOAD PROCESSES] ──────────────────────────────────────────────────────────
def load_processes(file_list, max_benign=None, label_filter=None):
    """Returns list of (tokens_np, label_int)."""
    BENIGN_KW = ('Benign', 'benign', 'balanced')
    benign_samples, malware_samples = [], []

    for fpath in tqdm(file_list, desc='[LOAD]', leave=False):
        is_benign_file = any(kw in fpath for kw in BENIGN_KW)
        if is_benign_file and max_benign and len(benign_samples) >= max_benign:
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue

        df.columns = [c.strip() for c in df.columns]
        if 'label' not in df.columns and 'Label' in df.columns:
            df = df.rename(columns={'Label': 'label'})
        for old, new in [('OpCode','OpCode'),('opcode','OpCode'),
                         ('Timestamp','Timestamp'),('timestamp','Timestamp'),
                         ('size','Size (Bytes)'),('offset','Offset (Bytes)')]:
            if new not in df.columns and old in df.columns:
                df = df.rename(columns={old: new})

        required = ['Timestamp', 'OpCode', 'Size (Bytes)', 'Offset (Bytes)', 'label']
        if not all(c in df.columns for c in required):
            del df; gc.collect(); continue

        pid_col = next((c for c in ['Process ID','PID','pid','Pid'] if c in df.columns), None)
        groups  = df.groupby(pid_col) if pid_col else [(0, df)]

        for _, proc_df in groups:
            proc_df = proc_df.sort_values('Timestamp').reset_index(drop=True)
            if len(proc_df) < 10:
                continue
            lbl = int(proc_df['label'].values.max())
            if label_filter is not None and lbl != label_filter:
                continue
            if lbl == 0 and max_benign and len(benign_samples) >= max_benign:
                continue
            # Only truncate benign processes (matches training notebook behaviour)
            # Malware must NOT be truncated -- ransomware signal may appear late
            if lbl == 0 and len(proc_df) > MAX_EVENTS_PER_PROC:
                proc_df = proc_df.iloc[:MAX_EVENTS_PER_PROC]

            tokens = preprocess_and_tokenize(proc_df)
            if len(tokens) == 0:
                continue
            (malware_samples if lbl == 1 else benign_samples).append((tokens, lbl))

        del df; gc.collect()

    samples = benign_samples + malware_samples
    print(f'  Loaded: {len(benign_samples)} benign + {len(malware_samples)} malware')
    return samples

# ── [EVALUATION] ──────────────────────────────────────────────────────────────
def eval_samples(samples):
    """Batch evaluator: returns metrics dict."""
    all_preds, all_labels, all_probs = [], [], []
    model.eval()
    with torch.no_grad():
        for tokens_np, label in tqdm(samples, desc='[Eval]', leave=False):
            tokens_cpu = torch.tensor(tokens_np, dtype=torch.long).unsqueeze(0)
            hidden = None
            final_prob = 0.0
            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
                final_prob = torch.sigmoid(logits).item()
            pred = 1 if final_prob >= DECISION_THRESHOLD else 0
            all_probs.append(final_prob)
            all_preds.append(pred)
            all_labels.append(label)

    tp = sum(p==1 and l==1 for p,l in zip(all_preds, all_labels))
    fn = sum(p==0 and l==1 for p,l in zip(all_preds, all_labels))
    fp = sum(p==1 and l==0 for p,l in zip(all_preds, all_labels))
    tn = sum(p==0 and l==0 for p,l in zip(all_preds, all_labels))
    total_mal = tp + fn
    mdr = fn / total_mal * 100 if total_mal > 0 else 0.0
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    report = classification_report(all_labels, all_preds,
                                   target_names=['Benign','Malware'],
                                   output_dict=True, zero_division=0)
    return {
        'MDR': round(mdr, 2),
        'AUC': round(auc, 4),
        'Recall':    round(report['Malware']['recall'], 4),
        'Precision': round(report['Malware']['precision'], 4),
        'F1':        round(report['Malware']['f1-score'], 4),
        'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn,
    }

def eval_mdr_streaming(samples):
    """Streaming MDR + MBD3 evaluator."""
    tp = fn = 0
    bytes_to_detect = []
    model.eval()
    with torch.no_grad():
        for tokens_np, label in tqdm(samples, desc='[MDR]', leave=False):
            if label == 0:
                continue
            tokens_cpu = torch.tensor(tokens_np, dtype=torch.long).unsqueeze(0)
            hidden = None
            detected = False
            bytes_enc = 0
            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
                prob = torch.sigmoid(logits).item()
                bytes_enc += (chunk.shape[1] // 2) * 4096
                if prob >= DECISION_THRESHOLD and not detected:
                    detected = True
                    bytes_to_detect.append(bytes_enc)
            if detected:
                tp += 1
            else:
                fn += 1
    total = tp + fn
    mdr  = fn / total * 100 if total > 0 else 0.0
    mbd3 = np.percentile(bytes_to_detect, 75) if bytes_to_detect else float('inf')
    return round(mdr, 2), round(mbd3 / 1024, 1)

# ── [MAIN EVAL LOOP] ──────────────────────────────────────────────────────────
results = {}

# Load benign once (shared across all family evaluations)
print('\n[STEP] Loading benign processes (shared)...')
benign_samples = load_processes(benign_files, max_benign=MAX_BENIGN, label_filter=0)
print(f'[STEP] Benign ready: {len(benign_samples)} processes')

for family in EVAL_FAMILIES:
    print(f'\n{"="*60}')
    print(f'  Evaluating: {family}')
    print(f'{"="*60}')

    family_files = [f for f in all_files if f'/{family}/' in f]
    if not family_files:
        print(f'  [WARN] No files found for {family}, skipping')
        continue

    print(f'  Files: {len(family_files)}')
    malware_samples = load_processes(family_files, label_filter=1)

    if not malware_samples:
        print(f'  [WARN] No malware processes for {family}, skipping')
        continue

    test_samples = benign_samples + malware_samples

    # Batch eval (classification report)
    metrics = eval_samples(test_samples)
    # Streaming MDR + MBD3
    mdr_stream, mbd3 = eval_mdr_streaming(test_samples)

    metrics['MDR_streaming'] = mdr_stream
    metrics['MBD3_KB']       = mbd3

    print(f'  MDR (batch)    = {metrics["MDR"]:.1f}%')
    print(f'  MDR (streaming)= {mdr_stream:.1f}%')
    print(f'  MBD3           = {mbd3:.1f} KB')
    print(f'  AUC            = {metrics["AUC"]:.4f}')
    print(f'  TP={metrics["TP"]}  FN={metrics["FN"]}  FP={metrics["FP"]}')

    results[family] = metrics
    gc.collect()

# ── [SAVE] ────────────────────────────────────────────────────────────────────
output = {
    'methodology': 'Eval-only: pre-trained model evaluated per family (no per-fold retraining)',
    'model': 'best_clear_ulstm.pth (Kaggle T4, opcode-fixed, LOFO BlackBasta unseen, best epoch=4)',
    'threshold': DECISION_THRESHOLD,
    'families': results,
}
with open(RESULTS_PATH, 'w') as f:
    json.dump(output, f, indent=2)
print(f'\n[DONE] Results saved to {RESULTS_PATH}')

# ── [SUMMARY TABLE] ───────────────────────────────────────────────────────────
print('\n' + '='*70)
print(f'{"Family":<15} {"MDR%":>6} {"MBD3_KB":>10} {"AUC":>7} {"TP":>5} {"FN":>5}')
print('-'*70)
for fam, m in sorted(results.items(), key=lambda x: x[1]['MDR_streaming']):
    print(f'{fam:<15} {m["MDR_streaming"]:>6.1f} {m["MBD3_KB"]:>10.1f} {m["AUC"]:>7.4f} {m["TP"]:>5} {m["FN"]:>5}')
print('='*70)
