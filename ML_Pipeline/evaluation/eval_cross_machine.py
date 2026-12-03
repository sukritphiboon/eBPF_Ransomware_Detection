# eval_cross_machine.py
# Evaluate retrained model on 14 runs from a DIFFERENT machine (cross-machine validation).
# These runs were NOT in training or evaluation — pure independent test.
import os, glob, gc, json, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

# CLEAR-style byte-overlap WaR/RaR
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'inference'))
from war_rar import compute_war_rar_batch

_PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
CROSS_MACHINE_DIR = os.path.join(_PROJECT_ROOT, 'Orchestrator_rw',
                                  'dataset_malware_collection', '240326')
MODEL_PATH = os.path.join(_PROJECT_ROOT, 'models', 'best_clear_ulstm.pth')
RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'cross_machine_results.json')
SKIP_FILES = ['process_tree', 'biosnoop_block_io']

VOCAB_SIZE = 1024
EMBED_DIM = 128
HIDDEN_SIZE = 64
CHUNK_SIZE = 200
DECISION_THRESHOLD = 0.30

device = torch.device('cpu')

# -- Tokenizer --
def preprocess_and_tokenize(df):
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64)
    timestamps = df['Timestamp'].values
    opcodes = df['OpCode'].values
    opcodes = np.where(opcodes == 2, 0, opcodes)
    sizes = df['Size (Bytes)'].values
    offsets = df['Offset (Bytes)'].fillna(0).values
    paths = df['Path Name'].fillna('').values
    prev_ts = np.empty_like(timestamps)
    prev_ts[0] = timestamps[0]; prev_ts[1:] = timestamps[:-1]
    lapse = timestamps - prev_ts; lapse[0] = 0.0
    # CLEAR-style byte-overlap WaR/RaR — use precomputed columns if available
    if 'WaR_overlap' in df.columns and 'RaR_overlap' in df.columns:
        war = df['WaR_overlap'].values.astype(np.int64)
        rar = df['RaR_overlap'].values.astype(np.int64)
    else:
        war, rar = compute_war_rar_batch(opcodes, paths, offsets, sizes)
    rename_flag = (opcodes == 5).astype(np.int64)
    delta_t = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)
    size_q = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)
    opcode_q = np.clip(opcodes.astype(np.int64), 0, 1)
    offset_pages = (offsets / 4096.0).astype(np.int64)
    offset_msb = np.clip((offset_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip(offset_pages & 0x3, 0, 3).astype(np.int64)
    auxiliary = (rename_flag << 2 | war << 1 | rar).astype(np.int64) & 0x7
    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary
    tokens = np.empty(n * 2, dtype=np.int64)
    tokens[0::2] = token1; tokens[1::2] = token2
    np.clip(tokens, 0, VOCAB_SIZE - 1, out=tokens)
    return tokens

# -- Model --
class Clear_uLSTM(nn.Module):
    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 1)
    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        last = self.dropout(out[:, -1, :])
        logits = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden

# -- Load model --
print(f'[MODEL] Loading: {MODEL_PATH}')
model = Clear_uLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE).to(device)
state = torch.load(MODEL_PATH, map_location=device, weights_only=False)
if 'model_state' in state:
    print(f'[MODEL] Epoch={state.get("epoch")}, val_loss={state.get("val_loss"):.4f}')
    state = state['model_state']
state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
model.load_state_dict(state, strict=True)
model.eval()

# -- Load cross-machine data --
runs = sorted(glob.glob(os.path.join(CROSS_MACHINE_DIR, 'RUN_*')))
print(f'[DATA] {len(runs)} cross-machine runs')

results = {}
all_tp = all_fn = 0

for run_dir in runs:
    run_name = os.path.basename(run_dir)
    parts = run_name.split('_')
    family = parts[2] if parts[1] == 'MIXED' else parts[1]

    pqs = [p for p in glob.glob(os.path.join(run_dir, '*.parquet'))
           if not any(s in os.path.basename(p) for s in SKIP_FILES)]
    if not pqs:
        continue

    df = pd.read_parquet(pqs[0])
    # Normalize columns
    if 'Label' in df.columns:
        df = df.rename(columns={'Label': 'label'})
    for old, new in [('OpCode','OpCode'),('Timestamp','Timestamp'),
                     ('Size (Bytes)','Size (Bytes)'),('Offset (Bytes)','Offset (Bytes)')]:
        pass  # already correct names

    pid_col = 'Process ID' if 'Process ID' in df.columns else 'pid'
    run_detected = False
    run_procs = 0
    run_tp = run_fn = 0

    for pid, grp in df.groupby(pid_col):
        grp = grp.sort_values('Timestamp').reset_index(drop=True)
        if len(grp) < 10:
            continue
        lbl = int(grp['label'].max()) if 'label' in grp.columns else 0
        if lbl == 0:
            continue

        run_procs += 1
        tokens = preprocess_and_tokenize(grp)
        if len(tokens) == 0:
            run_fn += 1
            continue

        tokens_t = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
        hidden = None
        detected = False
        for start in range(0, tokens_t.shape[1], CHUNK_SIZE * 2):
            chunk = tokens_t[:, start:start + CHUNK_SIZE * 2].to(device)
            if chunk.shape[1] == 0:
                break
            with torch.no_grad():
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach().float(), hidden[1].detach().float())
            prob = torch.sigmoid(logits).item()
            if prob >= DECISION_THRESHOLD:
                detected = True

        if detected:
            run_tp += 1
            run_detected = True
        else:
            run_fn += 1

    all_tp += run_tp
    all_fn += run_fn

    mdr = run_fn / (run_tp + run_fn) * 100 if (run_tp + run_fn) > 0 else 0
    print(f'  {run_name}: family={family} procs={run_procs} TP={run_tp} FN={run_fn} MDR={mdr:.1f}% detected={run_detected}')

    if family not in results:
        results[family] = {'tp': 0, 'fn': 0, 'runs_detected': 0, 'runs_total': 0}
    results[family]['tp'] += run_tp
    results[family]['fn'] += run_fn
    results[family]['runs_total'] += 1
    if run_detected:
        results[family]['runs_detected'] += 1

    del df; gc.collect()

# -- Summary --
print('\n' + '=' * 70)
print(f'{"Family":<15} {"TP":>5} {"FN":>5} {"MDR%":>7} {"Runs":>10}')
print('-' * 70)
total_runs_det = total_runs = 0
for fam in sorted(results):
    r = results[fam]
    mdr = r['fn'] / (r['tp'] + r['fn']) * 100 if (r['tp'] + r['fn']) > 0 else 0
    runs_str = f'{r["runs_detected"]}/{r["runs_total"]}'
    print(f'{fam:<15} {r["tp"]:>5} {r["fn"]:>5} {mdr:>6.1f}% {runs_str:>10}')
    total_runs_det += r['runs_detected']
    total_runs += r['runs_total']

total_mdr = all_fn / (all_tp + all_fn) * 100 if (all_tp + all_fn) > 0 else 0
print(f'{"TOTAL":<15} {all_tp:>5} {all_fn:>5} {total_mdr:>6.1f}% {total_runs_det}/{total_runs}')
print('=' * 70)

# -- Save --
output = {
    'description': 'Cross-machine validation: 14 runs from a different machine, never in training',
    'model': MODEL_PATH,
    'threshold': DECISION_THRESHOLD,
    'families': results,
    'total': {'tp': all_tp, 'fn': all_fn, 'mdr': round(total_mdr, 2),
              'runs_detected': total_runs_det, 'runs_total': total_runs},
}
with open(RESULTS_PATH, 'w') as f:
    json.dump(output, f, indent=2)
print(f'\n[OK] Saved: {RESULTS_PATH}')
