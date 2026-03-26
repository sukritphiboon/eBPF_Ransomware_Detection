# ============================================================
# TRACE: Full LOFO Sweep (All 10 Families)
# Kaggle version — self-contained, no external dependencies
# Run as a single cell in Kaggle notebook
# ============================================================
import os, glob, gc, json, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, roc_auc_score
from collections import Counter

# ── [CONFIG] ─────────────────────────────────────────────────────────────────
DATASET_PATHS  = [
    '/kaggle/input/datasets/brokenin/dataset-final-for-ai/dataset_final_for_ai/dataset_final_for_ai/',
    '/kaggle/input/datasets/brokenin/dataset-new-akira-lockbit/',
]
RESULTS_PATH   = '/kaggle/working/lofo_all_families.json'
SKIP_FILES     = ['process_tree', 'biosnoop_block_io']

VOCAB_SIZE     = 1024
EMBED_DIM      = 128
HIDDEN_SIZE    = 64
CHUNK_SIZE     = 200
EPOCHS         = 10
LR             = 0.001
DROPOUT        = 0.3
GRAD_CLIP      = 1.0
DECISION_THRESHOLD = 0.30
MAX_BENIGN          = 5000   # max benign processes per split (memory guard)
MAX_EVENTS_PER_PROC = 5000   # max events per process before tokenizing (memory guard)
PATIENCE       = 3

# OpCode: sensor emits READ=2, WRITE=1, RENAME=5
# Remap READ: 2 -> 0 before tokenization so opcode_q distinguishes R/W
READ_OPCODE  = 0
WRITE_OPCODE = 1

LOFO_FAMILIES = [
    'BlackBasta', 'Lockbit', 'IceFire', 'Akira', 'Monti',
    'Nitrogen', 'RansomEXX', 'Sodinokibi', 'HelloKitty', 'Guunra',
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[SYS] Device: {device}')
print(f'[SYS] PyTorch: {torch.__version__}')

# ── [TOKENIZER] ───────────────────────────────────────────────────────────────
def preprocess_and_tokenize(df):
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64)

    timestamps = df['Timestamp'].values
    opcodes    = df['OpCode'].values
    opcodes    = np.where(opcodes == 2, 0, opcodes)  # remap sensor READ=2 -> 0
    sizes      = df['Size (Bytes)'].values
    offsets    = df['Offset (Bytes)'].fillna(0).values

    prev_ts    = np.empty_like(timestamps)
    prev_ts[0] = timestamps[0]; prev_ts[1:] = timestamps[:-1]
    lapse      = timestamps - prev_ts; lapse[0] = 0.0

    prev_op    = np.empty_like(opcodes)
    prev_op[0] = opcodes[0]; prev_op[1:] = opcodes[:-1]

    war = ((prev_op == READ_OPCODE)  & (opcodes == WRITE_OPCODE)).astype(np.int64)
    rar = ((prev_op == READ_OPCODE)  & (opcodes == READ_OPCODE )).astype(np.int64)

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

# ── [DATASET] ─────────────────────────────────────────────────────────────────
class ProcessLevelDataset(Dataset):
    def __init__(self, samples):
        # samples: list of (tokens_np, label_int)
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens, label = self.samples[idx]
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(label, dtype=torch.float32)

def load_dataset(file_list, max_benign=None, max_events=MAX_EVENTS_PER_PROC):
    """Load parquet files -> list of (tokens, label) grouped by PID.
    Memory guards:
      - Skips pure-benign files entirely once max_benign is reached
      - Truncates each process to max_events rows before tokenizing
      - Frees each DataFrame after use
    """
    BENIGN_KEYWORDS = ('Benign', 'benign', 'balanced')

    benign_samples  = []
    malware_samples = []

    for fpath in tqdm(file_list, desc='[LOAD]', leave=False):
        # File-level early exit: skip benign-only files once cap reached
        is_benign_file = any(kw in fpath for kw in BENIGN_KEYWORDS)
        if is_benign_file and max_benign and len(benign_samples) >= max_benign:
            continue

        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue

        # normalise column names
        df.columns = [c.strip() for c in df.columns]
        if 'label' not in df.columns and 'Label' in df.columns:
            df = df.rename(columns={'Label': 'label'})
        if 'OpCode' not in df.columns and 'opcode' in df.columns:
            df = df.rename(columns={'opcode': 'OpCode'})
        if 'Timestamp' not in df.columns and 'timestamp' in df.columns:
            df = df.rename(columns={'timestamp': 'Timestamp'})
        if 'Size (Bytes)' not in df.columns and 'size' in df.columns:
            df = df.rename(columns={'size': 'Size (Bytes)'})
        if 'Offset (Bytes)' not in df.columns and 'offset' in df.columns:
            df = df.rename(columns={'offset': 'Offset (Bytes)'})

        required = ['Timestamp', 'OpCode', 'Size (Bytes)', 'Offset (Bytes)', 'label']
        if not all(c in df.columns for c in required):
            del df; gc.collect()
            continue

        # group by PID if available, else treat whole file as one process
        pid_col = None
        for c in ['Process ID', 'PID', 'pid', 'Pid']:
            if c in df.columns:
                pid_col = c
                break

        groups = df.groupby(pid_col) if pid_col else [(0, df)]

        for _, proc_df in groups:
            proc_df = proc_df.sort_values('Timestamp').reset_index(drop=True)
            if len(proc_df) < 10:
                continue
            lbl = int(proc_df['label'].values.max())   # 1 if any malware event

            # Process-level early exit for benign
            if lbl == 0 and max_benign and len(benign_samples) >= max_benign:
                continue

            # Truncate events before tokenizing (prevents huge token sequences)
            if len(proc_df) > max_events:
                proc_df = proc_df.iloc[:max_events]

            tokens = preprocess_and_tokenize(proc_df)
            if len(tokens) == 0:
                continue
            if lbl == 1:
                malware_samples.append((tokens, lbl))
            else:
                benign_samples.append((tokens, lbl))

        del df; gc.collect()   # free parquet memory immediately

    samples = benign_samples + malware_samples
    b, m = len(benign_samples), len(malware_samples)
    print(f'  Loaded: {b} benign + {m} malware = {b+m} processes')
    return ProcessLevelDataset(samples)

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

# ── [TRAINING] ────────────────────────────────────────────────────────────────
def train_one_epoch(model, dataset, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for tokens, label in tqdm(dataset, desc='[Train]', leave=False):
        tokens_cpu = tokens.unsqueeze(0)          # keep full sequence on CPU
        label      = label.unsqueeze(0).to(device)
        hidden = None
        loss   = torch.tensor(0.0, device=device)
        n_chunks = 0

        for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
            chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)  # move chunk to GPU
            if chunk.shape[1] == 0:
                break
            logits, hidden = model(chunk, hidden)
            # carry hidden state in float32
            hidden = (hidden[0].detach().float(), hidden[1].detach().float())
            chunk_loss = criterion(logits, label)
            if torch.isfinite(chunk_loss):
                loss = loss + chunk_loss
                n_chunks += 1

        if n_chunks == 0:
            continue

        loss = loss / n_chunks
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(dataset), 1)

def validate(model, dataset, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for tokens, label in tqdm(dataset, desc='[Val]', leave=False):
            tokens_cpu = tokens.unsqueeze(0)          # keep full sequence on CPU
            label      = label.unsqueeze(0).to(device)
            hidden = None
            proc_loss = 0.0
            n_chunks  = 0

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)  # move chunk to GPU
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
                chunk_loss = criterion(logits, label)
                if torch.isfinite(chunk_loss):
                    proc_loss += chunk_loss.item()
                    n_chunks  += 1

            if n_chunks > 0:
                total_loss += proc_loss / n_chunks   # per-process average

    return total_loss / max(len(dataset), 1)

# ── [EVALUATION] ──────────────────────────────────────────────────────────────
def evaluate(model, dataset, device, threshold=DECISION_THRESHOLD):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for tokens, label in tqdm(dataset, desc='[Eval]', leave=False):
            tokens_cpu = tokens.unsqueeze(0)          # keep full sequence on CPU
            hidden = None
            final_prob = 0.0

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)  # move chunk to GPU
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
                final_prob = torch.sigmoid(logits).item()

            pred = 1 if final_prob >= threshold else 0
            all_probs.append(final_prob)
            all_preds.append(pred)
            all_labels.append(int(label.item()))

    report = classification_report(all_labels, all_preds,
                                   target_names=['Benign', 'Malware'],
                                   output_dict=True, zero_division=0)
    print(classification_report(all_labels, all_preds,
                                target_names=['Benign', 'Malware'],
                                zero_division=0))
    auc = 0.0
    if len(set(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
        print(f'ROC-AUC: {auc:.4f}')

    tp = sum(p==1 and l==1 for p,l in zip(all_preds, all_labels))
    fp = sum(p==1 and l==0 for p,l in zip(all_preds, all_labels))
    fn = sum(p==0 and l==1 for p,l in zip(all_preds, all_labels))
    return {
        'precision': report['Malware']['precision'],
        'recall':    report['Malware']['recall'],
        'f1':        report['Malware']['f1-score'],
        'auc':       auc,
        'tp': tp, 'fp': fp, 'fn': fn,
    }

def compute_mdr_mbd3(model, test_dataset, device, threshold=DECISION_THRESHOLD):
    model.eval()
    tp = fn = 0
    bytes_to_detect = []

    with torch.no_grad():
        for tokens, label in test_dataset:
            if label.item() == 0.0:
                continue
            tokens_cpu = tokens.unsqueeze(0)          # keep full sequence on CPU
            hidden  = None
            detected = False
            bytes_enc = 0

            for start in range(0, tokens_cpu.shape[1], CHUNK_SIZE * 2):
                chunk = tokens_cpu[:, start:start + CHUNK_SIZE * 2].to(device)  # move chunk to GPU
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
                prob = torch.sigmoid(logits).item()
                bytes_enc += (chunk.shape[1] // 2) * 4096
                if prob >= threshold and not detected:
                    detected = True
                    bytes_to_detect.append(bytes_enc)

            if detected:
                tp += 1
            else:
                fn += 1

    total = tp + fn
    mdr  = fn / total * 100 if total > 0 else 0.0
    mbd3 = np.percentile(bytes_to_detect, 75) if bytes_to_detect else float('inf')
    print(f'[METRIC] MDR  = {mdr:.1f}%  (FN={fn}, TP={tp})')
    print(f'[METRIC] MBD3 = {mbd3/1024:.1f} KB')
    return mdr, mbd3

# ── [FILE SPLIT] ──────────────────────────────────────────────────────────────
all_files = sorted([
    f for dp in DATASET_PATHS
    for f in glob.glob(os.path.join(dp, '**', '*.parquet'), recursive=True)
])
all_files = [f for f in all_files if not any(s in os.path.basename(f) for s in SKIP_FILES)]
print(f'[DATA] Total files: {len(all_files)}')

# ── [LOFO LOOP] ───────────────────────────────────────────────────────────────
LOFO_RESULTS = {}

for unseen in LOFO_FAMILIES:
    print(f'\n{"="*60}')
    print(f'  LOFO: UNSEEN = {unseen}')
    print(f'{"="*60}')

    benign_files  = [f for f in all_files
                     if 'Benign' in f or 'benign' in f or 'balanced' in f.lower()]
    unseen_files  = [f for f in all_files if f'/{unseen}/' in f]
    known_malware = [f for f in all_files
                     if f not in benign_files and f not in unseen_files]

    from sklearn.model_selection import train_test_split as tts
    b_train, b_test = tts(benign_files, test_size=0.2, random_state=42)
    train_files_run = b_train + known_malware
    test_files_run  = b_test  + unseen_files

    print(f'  Train: {len(b_train)} benign + {len(known_malware)} malware = {len(train_files_run)} files')
    print(f'  Test : {len(b_test)} benign + {len(unseen_files)} unseen = {len(test_files_run)} files')

    # Load
    print('  Loading train...')
    train_ds = load_dataset(train_files_run, max_benign=MAX_BENIGN)
    print('  Loading test...')
    test_ds  = load_dataset(test_files_run,  max_benign=MAX_BENIGN)

    # Pos weight
    n_pos = sum(1 for _, l in train_ds.samples if l == 1)
    n_neg = len(train_ds) - n_pos
    ratio = n_neg / max(n_pos, 1)
    pw    = min(max(1.0, ratio / 2.0), 10.0)
    print(f'  Benign:Malware = {n_neg}:{n_pos}  pos_weight={pw:.2f}')

    # Model — no torch.compile inside loop (compiler cache accumulates ~2GB/call, causes OOM)
    _model    = Clear_uLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE, DROPOUT).to(device)
    optimizer = torch.optim.Adam(_model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5, patience=2)
    criterion = nn.BCEWithLogitsLoss(
                    pos_weight=torch.tensor([pw], device=device))

    best_val, patience_cnt, best_state = float('inf'), 0, None

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(_model, train_ds, optimizer, criterion, device)
        vl_loss = validate(_model, test_ds, criterion, device)
        scheduler.step(vl_loss)
        lr_now  = optimizer.param_groups[0]['lr']

        if vl_loss < best_val:
            best_val     = vl_loss
            best_state   = copy.deepcopy(_model.state_dict())
            patience_cnt = 0
            tag = '[SAVE]'
        else:
            patience_cnt += 1
            tag = f'[PATIENCE] {patience_cnt}/{PATIENCE}'

        print(f'  Ep {epoch:02d} | Train {tr_loss:.4f} | Val {vl_loss:.4f} '
              f'| LR {lr_now:.2e} | {tag}')

        if patience_cnt >= PATIENCE:
            print(f'  [STOP] Early stopping at epoch {epoch}')
            break

    _model.load_state_dict(best_state)

    # Evaluate
    print(f'\n  --- Evaluation (LOFO unseen: {unseen}) ---')
    metrics      = evaluate(_model, test_ds, device)
    mdr, mbd3    = compute_mdr_mbd3(_model, test_ds, device)

    LOFO_RESULTS[unseen] = {
        'MDR':       round(mdr, 2),
        'MBD3_KB':   round(mbd3 / 1024, 1),
        'AUC':       round(metrics['auc'], 4),
        'Recall':    round(metrics['recall'], 4),
        'Precision': round(metrics['precision'], 4),
        'F1':        round(metrics['f1'], 4),
        'TP':        metrics['tp'],
        'FP':        metrics['fp'],
        'FN':        metrics['fn'],
    }

    # Save immediately after each family
    with open(RESULTS_PATH, 'w') as f:
        json.dump(LOFO_RESULTS, f, indent=2)
    print(f'  [SAVED] {RESULTS_PATH}')

    # Free memory
    del _model, train_ds, test_ds, best_state
    gc.collect()
    torch.cuda.empty_cache()

# ── [SUMMARY] ─────────────────────────────────────────────────────────────────
print(f'\n{"="*70}')
print(f'  {"Family":<15} {"MDR%":>6} {"MBD3(KB)":>10} '
      f'{"AUC":>7} {"Recall":>8} {"Prec":>7} {"FP":>5}')
print(f'  {"-"*65}')
for fam, r in LOFO_RESULTS.items():
    print(f'  {fam:<15} {r["MDR"]:>5.1f}%  {r["MBD3_KB"]:>9,.0f}  '
          f'{r["AUC"]:>7.4f}  {r["Recall"]:>7.4f}  '
          f'{r["Precision"]:>6.4f}  {r["FP"]:>4}')
print(f'{"="*70}')
print(f'\n[DONE] Results saved to {RESULTS_PATH}')
