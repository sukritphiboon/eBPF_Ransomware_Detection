import os
import sys
import glob
import logging
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import gc
import warnings
import time
try:
    import psutil
    _PSUTIL_OK = True
except ImportError:
    _PSUTIL_OK = False

# ==========================================
# [LOG] LOGGING SETUP - stdout + file
# ==========================================
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

class _TeeStream:
    """Write to both original stream and log file simultaneously."""
    def __init__(self, original, log_fh):
        self.original = original
        self.log_fh = log_fh
    def write(self, text):
        self.original.write(text)
        self.original.flush()
        self.log_fh.write(text)
        self.log_fh.flush()
    def flush(self):
        self.original.flush()
        self.log_fh.flush()

_log_fh = open(LOG_FILE, "w", encoding="utf-8")
sys.stdout = _TeeStream(sys.__stdout__, _log_fh)
sys.stderr = _TeeStream(sys.__stderr__, _log_fh)
print(f"[LOG] Log file: {LOG_FILE}")


def check_ram(label=""):
    """แสดงสถานะ RAM ปัจจุบัน (ต้องติดตั้ง psutil)"""
    if not _PSUTIL_OK:
        return
    m = psutil.virtual_memory()
    used_gb = m.used / 1024**3
    total_gb = m.total / 1024**3
    free_gb = m.available / 1024**3
    pct = m.percent
    warn = " [WARN] RAM ใกล้เต็ม!" if pct > 85 else ""
    tag = f"[{label}] " if label else ""
    print(f"[SYS] {tag}RAM: {used_gb:.1f}/{total_gb:.1f} GB used "
          f"({pct:.0f}%) | free: {free_gb:.1f} GB{warn}")

warnings.filterwarnings('ignore')

# ==========================================
# [CFG] 1. CONFIGURATION
# ==========================================
DATA_DIR = "./dataset_final_for_ai"
MODEL_SAVE_PATH = "best_clear_ulstm.pth"
UNSEEN_MALWARE = "BlackBasta"

# --- Hyperparameters ---
CHUNK_SIZE = 100        # จำนวน Token ต่อ TBPTT step (= 50 คำสั่ง I/O x 2 tokens/cmd)
BATCH_SIZE = 1          # ประมวลผลทีละ 1 Process เพื่อรักษา Hidden State อย่างสมบูรณ์
EPOCHS = 10
LEARNING_RATE = 1e-3
VOCAB_SIZE = 1024       # 10-bit Token Space (0 - 1023)
EMBED_DIM = 128         # Embedding Dimension
HIDDEN_SIZE = 64        # LSTM Hidden Units
GRAD_CLIP = 1.0         # Gradient Clipping Norm (ป้องกัน Exploding Gradient)
PATIENCE = 3            # Early Stopping Patience (จำนวน Epoch ที่ยอมให้ไม่ดีขึ้น)
MAX_EVENTS_BENIGN = 5000   # Downsample Benign process ตอน Train
MIN_TOKENS_THRESHOLD = 10  # ข้าม Process ที่สั้นเกินไป
DECISION_THRESHOLD = 0.3   # Lowered from 0.5 -> easier to flag malware -> higher recall

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[START] CLEAR TOKENIZED STATEFUL uLSTM | Device: {DEVICE}")

# OpCode: sensor emits READ=2, WRITE=1, RENAME=5
# Remap READ: 2 -> 0 before tokenization so opcode_q distinguishes R/W
READ_OPCODE = 0
WRITE_OPCODE = 1


# ==========================================
# [BUILD] 2. PRE-PROCESSING (Bitwise Quantization)
# ==========================================
def preprocess_and_tokenize(df):
    """
    รับ DataFrame ที่ sort by Timestamp แล้ว
    คำนวณ I/O Pattern -> Quantize -> Bitwise Pack เป็น 10-bit Tokens
    ส่งคืน numpy array ของ Token IDs (dtype=int64)

    Token Layout (2 tokens ต่อ 1 I/O event):
      Token1 [bit9=0]: [0 | delta_t(4b) | size(4b) | opcode(1b)]
      Token2 [bit9=1]: [1 | offset_msb(4b) | offset_lsb(2b) | aux(3b)]

    ทั้ง 2 tokens รวม = 10 + 10 = 20 bits ต่อ I/O event
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.int64)

    # --- 1. คำนวณ Temporal & Dependency Patterns (Vectorized) ---
    timestamps = df['Timestamp'].values
    opcodes = df['OpCode'].values
    opcodes = np.where(opcodes == 2, 0, opcodes)  # remap sensor READ=2 -> 0
    sizes = df['Size (Bytes)'].values
    offsets = df['Offset (Bytes)'].fillna(0).values

    # Lapse: ผลต่างเวลาระหว่าง I/O ที่ติดกัน
    prev_timestamps = np.empty_like(timestamps)
    prev_timestamps[0] = timestamps[0]
    prev_timestamps[1:] = timestamps[:-1]
    lapse = timestamps - prev_timestamps
    lapse[0] = 0.0

    # I/O Dependency Patterns (WaR, RaR, RaW)
    prev_opcodes = np.empty_like(opcodes)
    prev_opcodes[0] = opcodes[0]
    prev_opcodes[1:] = opcodes[:-1]

    war = ((prev_opcodes == READ_OPCODE) & (opcodes == WRITE_OPCODE)).astype(np.int64)
    rar = ((prev_opcodes == READ_OPCODE) & (opcodes == READ_OPCODE)).astype(np.int64)
    raw = ((prev_opcodes == WRITE_OPCODE) & (opcodes == READ_OPCODE)).astype(np.int64)

    # --- 2. Quantization (บีบค่าลง Bit-field ที่กำหนด) ---

    # delta_t -> 4 bits (0-15) ด้วย Log-scale ของ milliseconds
    delta_t = np.clip(
        np.floor(np.log2(lapse * 1000.0 + 1.0)),
        0, 15
    ).astype(np.int64)

    # size -> 4 bits (0-15) ด้วย Log-scale ของ bytes
    size_q = np.clip(
        np.floor(np.log2(sizes.astype(np.float64) + 1.0)),
        0, 15
    ).astype(np.int64)

    # opcode -> 1 bit (0 = Read, 1 = Write)
    opcode_q = np.clip(opcodes.astype(np.int64), 0, 1)

    # offset -> 6 bits แบ่งเป็น MSB(4b) + LSB(2b) ผ่าน Page-unit (4096B)
    offset_pages = (offsets / 4096.0).astype(np.int64)
    offset_msb = np.clip((offset_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip(offset_pages & 0x3, 0, 3).astype(np.int64)

    # auxiliary -> 3 bits: WaR(bit0) | RaR(bit1) | RaW(bit2)
    auxiliary = (war | (rar << 1) | (raw << 2)).astype(np.int64) & 0x7

    # --- 3. Bitwise Packing เป็น 10-bit Token ---
    # Token1: bit9=0 -> [0 | delta_t(4) | size(4) | opcode(1)]
    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q

    # Token2: bit9=1 -> [1 | offset_msb(4) | offset_lsb(2) | aux(3)]
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    # --- 4. Interleave: [t1_0, t2_0, t1_1, t2_1, ...] ---
    tokens = np.empty(n * 2, dtype=np.int64)
    tokens[0::2] = token1
    tokens[1::2] = token2

    # Clamp เพื่อความปลอดภัย (ต้องอยู่ใน [0, 1023])
    np.clip(tokens, 0, VOCAB_SIZE - 1, out=tokens)

    return tokens


def decode_token_for_debug(token_id):
    """
    Utility สำหรับ Debug: แปลง Token ID กลับเป็นค่า Field ดั้งเดิม
    เพื่อตรวจสอบว่า Bitwise Packing ถูกต้อง
    """
    token_id = int(token_id)
    token_type = (token_id >> 9) & 0x1

    if token_type == 0:
        return {
            'type': 'IO_CMD',
            'delta_t_q': (token_id >> 5) & 0xF,
            'size_q': (token_id >> 1) & 0xF,
            'opcode': token_id & 0x1,
        }
    else:
        return {
            'type': 'IO_CTX',
            'offset_msb': (token_id >> 5) & 0xF,
            'offset_lsb': (token_id >> 3) & 0x3,
            'war': token_id & 0x1,
            'rar': (token_id >> 1) & 0x1,
            'raw': (token_id >> 2) & 0x1,
        }


def verify_tokenization_integrity(sample_df, num_samples=5):
    """
    ตรวจสอบความถูกต้องของ Tokenization Pipeline
    โดยเทียบค่า Encode -> Decode กลับ
    """
    tokens = preprocess_and_tokenize(sample_df)
    print(f"\n[SEARCH] Tokenization Integrity Check ({num_samples} events):")
    print("-" * 60)

    for i in range(min(num_samples, len(sample_df))):
        t1 = decode_token_for_debug(tokens[i * 2])
        t2 = decode_token_for_debug(tokens[i * 2 + 1])
        row = sample_df.iloc[i]
        print(f"  Event[{i}] OpCode={int(row['OpCode'])} Size={int(row['Size (Bytes)'])}B")
        print(f"    -> Token1(ID={tokens[i*2]:4d}): {t1}")
        print(f"    -> Token2(ID={tokens[i*2+1]:4d}): {t2}")

    # ตรวจว่า Token อยู่ในช่วง Vocab
    assert tokens.max() < VOCAB_SIZE, f"Token out of range: max={tokens.max()}"
    assert tokens.min() >= 0, f"Negative token found: min={tokens.min()}"
    print(f"  [OK] All {len(tokens)} tokens in valid range [0, {VOCAB_SIZE - 1}]")
    print(f"  [CHART] Unique tokens used: {len(np.unique(tokens))}/{VOCAB_SIZE}")
    return tokens


# ==========================================
# [PKG] 3. DATASET (Process-Level, Variable Length)
# ==========================================
class ProcessLevelDataset(Dataset):
    """
    แต่ละ item = Token Sequence ทั้งหมดของ 1 Process (ความยาวไม่เท่ากัน)
    Batch Size ต้องเป็น 1 เพราะ Collation ไม่ต้อง Pad
    """

    def __init__(self, file_list, is_train=True):
        self.process_tokens = []
        self.labels = []
        self.metadata = []  # เก็บ (filename, pid) ไว้ debug

        required_cols = ['Timestamp', 'Process ID', 'OpCode',
                         'Size (Bytes)', 'Offset (Bytes)', 'Label']

        for f in tqdm(file_list, desc="Extracting Process Tokens", ascii=True):
            try:
                df = pd.read_parquet(f, columns=required_cols)
                if df.empty:
                    continue

                # Sort ระดับ Process -> Timestamp เพื่อรักษาลำดับ I/O
                df = df.sort_values(by=['Process ID', 'Timestamp'])

                fname = os.path.basename(f)

                for pid, group in df.groupby('Process ID'):
                    label = 1.0 if group['Label'].max() > 0 else 0.0

                    # Downsample Benign ตอน Train เพื่อลด Class Imbalance
                    if is_train and len(group) > MAX_EVENTS_BENIGN and label == 0.0:
                        group = group.iloc[:MAX_EVENTS_BENIGN]

                    tokens = preprocess_and_tokenize(group)

                    if len(tokens) < MIN_TOKENS_THRESHOLD:
                        continue

                    self.process_tokens.append(
                        torch.tensor(tokens, dtype=torch.long)
                    )
                    self.labels.append(
                        torch.tensor(label, dtype=torch.float32)
                    )
                    self.metadata.append((fname, pid))

                del df
                gc.collect()

            except Exception as e:
                print(f"  [WARN] Skip {os.path.basename(f)}: {e}")

        # --- แสดงสถิติ Dataset ---
        n_benign = sum(1 for lbl in self.labels if lbl.item() == 0.0)
        n_malware = sum(1 for lbl in self.labels if lbl.item() == 1.0)
        total_tokens = sum(len(t) for t in self.process_tokens)
        avg_len = total_tokens / max(len(self.labels), 1)

        mode_str = "Train" if is_train else "Test"
        print(f"[OK] {mode_str} Dataset: {len(self.labels)} Processes "
              f"(Benign={n_benign}, Malware={n_malware})")
        print(f"   Total Tokens: {total_tokens:,} | "
              f"Avg Tokens/Process: {avg_len:,.0f}")

    def __len__(self):
        return len(self.process_tokens)

    def __getitem__(self, idx):
        return self.process_tokens[idx], self.labels[idx]


# ==========================================
# [MODEL] 4. STATEFUL uLSTM ARCHITECTURE
# ==========================================
class Clear_uLSTM(nn.Module):
    """
    Pure Embedding-based LSTM - ไม่มี Continuous Feature ใดๆ เลย

    Architecture:
      Embedding(1024, 128) -> LSTM(128, 64) -> FC(64, 1)

    การรับ Input: Token IDs เท่านั้น (integer 0-1023)
    Hidden State: ส่งผ่านข้าม Chunk เพื่อรักษา Long-term Memory (TBPTT)
    """

    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super(Clear_uLSTM, self).__init__()

        # Embedding: แปลง Token ID -> Dense Vector
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim
        )

        # LSTM: เรียนรู้ Temporal Pattern จาก Embedding Sequence
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # Classifier Head: ตัดสินใจ Benign/Malware
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, hidden=None):
        """
        Args:
            x:      (batch=1, chunk_len) - Token IDs
            hidden: (h_0, c_0) จาก Chunk ก่อนหน้า หรือ None ถ้าเริ่มใหม่

        Returns:
            logits: (batch,) - raw score ก่อน Sigmoid
            hidden: (h_n, c_n) - ส่งต่อให้ Chunk ถัดไป
        """
        # Embedding lookup: (B, T) -> (B, T, embed_dim)
        emb = self.embedding(x)

        # LSTM forward: ส่ง hidden จากรอบก่อน (หัวใจของ Stateful)
        out, hidden = self.lstm(emb, hidden)

        # ดึง output ของ time-step สุดท้าย: (B, hidden_size)
        last_out = out[:, -1, :]

        # Linear projection -> logits (ห้ามใส่ Sigmoid ตรงนี้
        # เพราะ BCEWithLogitsLoss ทำ Sigmoid ภายในแล้ว)
        logits = self.fc(last_out).squeeze(-1)

        return logits, hidden

    def count_parameters(self):
        """นับจำนวน Trainable Parameters ทั้งหมด"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==========================================
# [METRIC] 5. HELPER FUNCTIONS
# ==========================================
def split_lofo(all_files, unseen_family):
    """
    Leave-One-Family-Out (LOFO) Data Split
    - Train: Benign(80%) + Known Malware (ทุกตระกูลยกเว้น unseen)
    - Test:  Benign(20%) + Unseen Malware (ตระกูลที่กันไว้ทดสอบ Zero-day)
    """
    benign_files = [f for f in all_files if "Benign" in f or "benign" in f or "balanced" in f.lower()]
    unseen_files = [f for f in all_files if unseen_family in f]
    known_malware = [f for f in all_files
                     if f not in benign_files and f not in unseen_files]

    # แบ่ง Benign 80/20
    b_train, b_test = train_test_split(
        benign_files, test_size=0.2, random_state=42
    )

    train_files = b_train + known_malware
    test_files = b_test + unseen_files

    print(f"\n[DIR] LOFO Split (Unseen Family: {unseen_family}):")
    print(f"   Train: {len(b_train)} Benign + {len(known_malware)} Known Malware "
          f"= {len(train_files)} files")
    print(f"   Test:  {len(b_test)} Benign + {len(unseen_files)} Unseen Malware "
          f"= {len(test_files)} files")

    return train_files, test_files


def compute_pos_weight(dataset):
    """
    คำนวณ pos_weight สำหรับ BCEWithLogitsLoss
    เพื่อชดเชย Class Imbalance (Benign มักมากกว่า Malware)
    """
    n_benign = sum(1 for lbl in dataset.labels if lbl.item() == 0.0)
    n_malware = sum(1 for lbl in dataset.labels if lbl.item() == 1.0)

    if n_malware == 0:
        print("[WARN] ไม่พบ Malware ใน Dataset! ใช้ pos_weight=1.0")
        return torch.tensor([1.0])

    ratio = n_benign / n_malware
    # หาร 2 เพื่อไม่ให้ Overcompensate + cap ที่ 10.0 ป้องกัน FP สูง
    weight = min(max(1.0, ratio / 2.0), 10.0)
    print(f"[BAL] Class Balance: Benign={n_benign}, Malware={n_malware}, "
          f"raw_ratio={ratio:.1f}x, pos_weight={weight:.2f} (capped at 10)")

    return torch.tensor([weight], dtype=torch.float32)


def compute_mdr_mbd3(model, test_ds, device, threshold=DECISION_THRESHOLD,
                     chunk_size=CHUNK_SIZE):
    """
    คำนวณ MDR และ MBD3 ตาม CLEAR paper definition:

    MDR (Missed Detection Rate):
        = % ของ malware process ที่ model ตรวจไม่พบ
        = FN / (TP + FN) x 100

    MBD (MegaBytes to Detection):
        = bytes ที่ถูก encrypt ก่อน model จะ detect ได้ครั้งแรก (per process)
        - ตรวจเจอ (TP): bytes ที่ถูกเขียนใน chunks ก่อนถึง chunk แรกที่ detected
        - ตรวจไม่เจอ (FN): bytes ทั้งหมดของ process นั้น (ถือว่า corrupted ทั้งหมด)

    MBD3 = 75th percentile (Q3) ของ MBD distribution ทั้งหมด
    """
    model.eval()
    mbd_bytes_per_process = []
    n_malware = 0
    n_fn = 0

    with torch.no_grad():
        for idx in range(len(test_ds)):
            label = test_ds.labels[idx].item()
            if label != 1.0:
                continue

            n_malware += 1
            cum_writes = test_ds.cumulative_writes[idx]
            tokens = test_ds.process_tokens[idx]
            tokens_dev = tokens.unsqueeze(0).to(device)
            seq_len = tokens_dev.size(1)

            hidden = None
            detected_at_bytes = None

            for i in range(0, seq_len, chunk_size):
                chunk = tokens_dev[:, i:i + chunk_size]
                if chunk.size(1) == 0:
                    continue
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
                score = torch.sigmoid(logits).item()

                if score >= threshold and detected_at_bytes is None:
                    end_token = min(i + chunk.size(1), seq_len)
                    end_event = min(end_token // 2, len(cum_writes) - 1)
                    detected_at_bytes = float(cum_writes[end_event])

            if detected_at_bytes is None:
                n_fn += 1
                detected_at_bytes = float(cum_writes[-1]) if len(cum_writes) > 0 else 0.0

            mbd_bytes_per_process.append(detected_at_bytes)

    mdr = (n_fn / max(n_malware, 1)) * 100.0

    if mbd_bytes_per_process:
        mbd_mb = [b / (1024 * 1024) for b in mbd_bytes_per_process]
        mbd3 = float(np.percentile(mbd_mb, 75))
        mbd_mean = float(np.mean(mbd_mb))
        mbd_median = float(np.median(mbd_mb))
    else:
        mbd3 = mbd_mean = mbd_median = 0.0

    return {
        'MDR': mdr,
        'MBD3': mbd3,
        'MBD_mean': mbd_mean,
        'MBD_median': mbd_median,
        'n_malware': n_malware,
        'n_fn': n_fn,
    }


def plot_training_curves(train_losses, val_losses, val_accs, save_path="training_curves.png"):
    """บันทึกกราฟ Training/Validation Loss และ Accuracy"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(train_losses) + 1)

    # Loss Curves
    ax1.plot(epochs_range, train_losses, 'b-o', label='Train Loss', markersize=4)
    ax1.plot(epochs_range, val_losses, 'r-o', label='Val Loss', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy Curve
    ax2.plot(epochs_range, val_accs, 'g-o', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'Zero-Day Detection Accuracy')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[CHART] Training curves saved -> {save_path}")


def plot_confusion_matrix(y_true, y_pred, unseen_family, save_path="confusion_matrix.png"):
    """บันทึก Confusion Matrix เป็นภาพ"""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Benign", f"Zero-Day\n({unseen_family})"],
                yticklabels=["Benign", f"Zero-Day\n({unseen_family})"],
                ax=ax)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    ax.set_title(f'CLEAR uLSTM - Zero-Day Detection\n(Unseen: {unseen_family})')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[CHART] Confusion matrix saved -> {save_path}")


# ==========================================
# [START] 6. MAIN TRAINING LOOP (TBPTT)
# ==========================================
def run_clear_training():
    """
    Training Loop หลักที่ใช้เทคนิค:
    1. Truncated BPTT  - หั่น Sequence เป็น Chunk แล้ว Backprop ทีละ Chunk
    2. Stateful LSTM   - ส่ง Hidden State ข้าม Chunk (Detach เฉพาะ Graph)
    3. Process-level   - รีเซ็ต Hidden เฉพาะตอนเริ่ม Process ใหม่
    """
    start_time = time.time()

    # --- Data Discovery ---
    all_files = glob.glob(
        os.path.join(DATA_DIR, "**", "*.parquet"), recursive=True
    )
    # กรองออกไฟล์ที่ไม่มีคอลัมน์ Timestamp
    SKIP_FILES = {"process_tree.parquet", "biosnoop_block_io.parquet"}
    all_files = [f for f in all_files
                 if os.path.basename(f) not in SKIP_FILES]
    if not all_files:
        print(f"[ERR] ไม่พบไฟล์ Parquet ใน {DATA_DIR}")
        return

    print(f"[DIR] พบไฟล์ทั้งหมด: {len(all_files)}")
    check_ram("เริ่มต้น")

    # --- LOFO Split ---
    train_files, test_files = split_lofo(all_files, UNSEEN_MALWARE)

    # --- Build Datasets ---
    print("\n[PKG] โหลด Train Dataset...")
    train_ds = ProcessLevelDataset(train_files, is_train=True)
    check_ram("หลังโหลด Train")
    print("\n[PKG] โหลด Test Dataset...")
    test_ds = ProcessLevelDataset(test_files, is_train=False)
    check_ram("หลังโหลด Test")

    if len(train_ds) == 0 or len(test_ds) == 0:
        print("[ERR] Dataset ว่างเปล่า ยกเลิกการเทรน")
        return

    # --- Tokenization Integrity Check (ทำครั้งเดียวกับ Process แรก) ---
    if len(train_ds) > 0:
        # หา Process แรกที่มี Token มากพอจะ Debug ได้
        sample_f = train_files[0]
        try:
            sample_df = pd.read_parquet(
                sample_f,
                columns=['Timestamp', 'Process ID', 'OpCode',
                         'Size (Bytes)', 'Offset (Bytes)', 'Label']
            )
            sample_df = sample_df.sort_values(['Process ID', 'Timestamp'])
            first_pid = sample_df['Process ID'].iloc[0]
            sample_group = sample_df[sample_df['Process ID'] == first_pid].head(10)
            if len(sample_group) >= 5:
                verify_tokenization_integrity(sample_group, num_samples=5)
            del sample_df, sample_group
            gc.collect()
        except Exception:
            pass  # ไม่เป็นไร ถ้า Debug ไม่ได้ก็ข้ามไป

    # --- DataLoaders (Batch=1 เพราะ Variable Length) ---
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # --- Model ---
    model = Clear_uLSTM(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE
    ).to(DEVICE)

    print(f"\n[MODEL] Model Architecture:")
    print(f"   Embedding: {VOCAB_SIZE} x {EMBED_DIM}")
    print(f"   LSTM:      {EMBED_DIM} -> {HIDDEN_SIZE}")
    print(f"   Params:    {model.count_parameters():,}")
    print(model)

    # --- Loss & Optimizer ---
    pos_weight = compute_pos_weight(train_ds).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # --- Learning Rate Scheduler (Reduce on Plateau) ---
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    # --- Training State ---
    best_val_loss = float('inf')
    patience_counter = 0
    history = {
        'train_loss': [], 'val_loss': [], 'val_acc': []
    }

    print(f"\n[HOT] เริ่มเทรนด้วย TBPTT (Chunk={CHUNK_SIZE}, "
          f"GradClip={GRAD_CLIP})...")
    print("=" * 60)

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        # =====================
        # TRAINING PHASE
        # =====================
        model.train()
        train_loss_sum = 0.0
        train_chunks = 0

        for tokens, label in tqdm(train_loader,
                                  desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            tokens = tokens.to(DEVICE)   # (1, seq_len)
            label = label.to(DEVICE)     # (1,)

            # Process ใหม่ -> รีเซ็ต Hidden State
            hidden = None
            seq_len = tokens.size(1)

            # --- TBPTT: หั่นเป็น Chunk แล้ว Backprop ทีละ Chunk ---
            for i in range(0, seq_len, CHUNK_SIZE):
                chunk = tokens[:, i:i + CHUNK_SIZE]

                if chunk.size(1) == 0:
                    continue

                optimizer.zero_grad()

                logits, hidden = model(chunk, hidden)
                loss = criterion(logits, label)

                loss.backward()

                # Gradient Clipping ป้องกัน Exploding Gradient
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRAD_CLIP
                )

                optimizer.step()

                # Detach Hidden State: ตัด Computational Graph
                # แต่ยังรักษา "ค่าความจำ" (h, c) ไว้ส่งต่อ Chunk ถัดไป
                hidden = (hidden[0].detach(), hidden[1].detach())

                train_loss_sum += loss.item()
                train_chunks += 1

        avg_train_loss = train_loss_sum / max(train_chunks, 1)

        # =====================
        # VALIDATION PHASE
        # =====================
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        all_scores = []  # raw sigmoid scores สำหรับ AUC

        with torch.no_grad():
            for tokens, label in tqdm(test_loader,
                                      desc=f"Epoch {epoch+1}/{EPOCHS} [Val]",
                                      leave=False):
                tokens = tokens.to(DEVICE)
                label = label.to(DEVICE)

                # Process ใหม่ -> รีเซ็ต Hidden
                hidden = None
                seq_len = tokens.size(1)

                # วิ่ง TBPTT จนครบทุก Chunk
                # ใช้ logits จาก Chunk สุดท้ายเป็นการตัดสินใจ
                for i in range(0, seq_len, CHUNK_SIZE):
                    chunk = tokens[:, i:i + CHUNK_SIZE]
                    if chunk.size(1) == 0:
                        continue
                    logits, hidden = model(chunk, hidden)

                # Loss ของ Process นี้ (จาก Chunk สุดท้าย)
                loss = criterion(logits, label)
                val_loss_sum += loss.item()

                # Prediction
                score = torch.sigmoid(logits).item()
                pred = 1.0 if score >= DECISION_THRESHOLD else 0.0

                val_correct += int(pred == label.item())
                val_total += 1

                all_preds.append(int(pred))
                all_labels.append(int(label.item()))
                all_scores.append(score)

        avg_val_loss = val_loss_sum / max(val_total, 1)
        val_acc = (val_correct / max(val_total, 1)) * 100.0

        # AUC (ถ้ามีทั้ง 2 class)
        try:
            auc = roc_auc_score(all_labels, all_scores)
            auc_str = f"{auc:.4f}"
        except ValueError:
            auc_str = "N/A"

        epoch_time = time.time() - epoch_start

        # --- Epoch Summary ---
        check_ram(f"Epoch {epoch+1}")
        current_lr = optimizer.param_groups[0]['lr']
        print(f"[CHART] Epoch {epoch+1}/{EPOCHS} "
              f"| Train Loss: {avg_train_loss:.4f} "
              f"| Val Loss: {avg_val_loss:.4f} "
              f"| Acc: {val_acc:.2f}% "
              f"| AUC: {auc_str} "
              f"| LR: {current_lr:.6f} "
              f"| Time: {epoch_time:.0f}s")

        # --- Record History ---
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        # --- LR Scheduler Step ---
        scheduler.step(avg_val_loss)

        # --- Early Stopping & Checkpointing ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_acc': val_acc,
            }, MODEL_SAVE_PATH)
            print(f"   [STAR] Best model saved -> {MODEL_SAVE_PATH} "
                  f"(Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"   [WAIT] No improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print(f"\n[STOP] Early Stopping triggered at Epoch {epoch+1}")
                break

    # ==========================================
    # [TARGET] FINAL EVALUATION (โหลด Best Checkpoint)
    # ==========================================
    print("\n" + "=" * 60)
    print(f"[CHART] FINAL ZERO-DAY EVALUATION (Unseen: {UNSEEN_MALWARE})")
    print("=" * 60)

    # โหลด Best Model
    checkpoint = torch.load(MODEL_SAVE_PATH, weights_only=False,
                            map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    final_preds = []
    final_labels = []
    final_scores = []

    with torch.no_grad():
        for tokens, label in tqdm(test_loader, desc="Final Evaluation"):
            tokens = tokens.to(DEVICE)

            hidden = None
            seq_len = tokens.size(1)

            for i in range(0, seq_len, CHUNK_SIZE):
                chunk = tokens[:, i:i + CHUNK_SIZE]
                if chunk.size(1) == 0:
                    continue
                logits, hidden = model(chunk, hidden)

            score = torch.sigmoid(logits).item()
            pred = 1.0 if score >= DECISION_THRESHOLD else 0.0

            final_preds.append(int(pred))
            final_labels.append(int(label.item()))
            final_scores.append(score)

    # --- Classification Report ---
    print(classification_report(
        final_labels, final_preds,
        target_names=["Benign", f"Zero-Day ({UNSEEN_MALWARE})"],
        digits=4
    ))

    # --- AUC ---
    try:
        final_auc = roc_auc_score(final_labels, final_scores)
        print(f"[TARGET] ROC-AUC Score: {final_auc:.4f}")
    except ValueError:
        print("[WARN] ROC-AUC: ไม่สามารถคำนวณได้ (มีแค่ 1 class ใน Test Set)")

    # --- Confusion Matrix ---
    cm = confusion_matrix(final_labels, final_preds)
    print(f"\nConfusion Matrix:")
    print(f"  True Benign  -> Predict Benign: {cm[0][0]:,} | "
          f"Predict Malware (FP): {cm[0][1]:,}")
    if cm.shape[0] > 1:
        print(f"  True Malware -> Predict Benign (FN): {cm[1][0]:,} | "
              f"Predict Malware (TP): {cm[1][1]:,}")

    # --- Save Plots ---
    plot_training_curves(
        history['train_loss'], history['val_loss'], history['val_acc'],
        save_path="training_curves.png"
    )
    plot_confusion_matrix(
        final_labels, final_preds, UNSEEN_MALWARE,
        save_path="confusion_matrix.png"
    )

    total_time = time.time() - start_time
    print(f"\n[OK] Training Complete! Total Time: {total_time/60:.1f} minutes")
    print(f"   Best Checkpoint: {MODEL_SAVE_PATH} "
          f"(Epoch {checkpoint['epoch']}, "
          f"Val Loss: {checkpoint['val_loss']:.4f})")


# ==========================================
# [PRED] 7. INFERENCE FUNCTION (สำหรับ Production)
# ==========================================
def predict_single_process(model, token_sequence, device, threshold=0.5):
    """
    ทำนายว่า Process เดียวเป็น Malware หรือไม่

    Args:
        model:          Clear_uLSTM ที่โหลด weights แล้ว
        token_sequence: numpy array หรือ torch.Tensor ของ Token IDs
        device:         torch.device
        threshold:      Cutoff สำหรับตัดสิน (default=0.5)

    Returns:
        dict: {'prediction': 0/1, 'score': float, 'label': str}
    """
    model.eval()

    if isinstance(token_sequence, np.ndarray):
        token_sequence = torch.tensor(token_sequence, dtype=torch.long)

    tokens = token_sequence.unsqueeze(0).to(device)  # (1, seq_len)
    hidden = None

    with torch.no_grad():
        for i in range(0, tokens.size(1), CHUNK_SIZE):
            chunk = tokens[:, i:i + CHUNK_SIZE]
            if chunk.size(1) == 0:
                continue
            logits, hidden = model(chunk, hidden)

    score = torch.sigmoid(logits).item()
    pred = 1 if score >= DECISION_THRESHOLD else 0

    return {
        'prediction': pred,
        'score': score,
        'label': 'MALWARE' if pred == 1 else 'BENIGN'
    }


def load_model_for_inference(checkpoint_path, device=None):
    """
    โหลดโมเดลจาก Checkpoint สำหรับใช้งานจริง

    Returns:
        model: Clear_uLSTM พร้อมใช้งาน
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Clear_uLSTM(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE
    ).to(device)

    checkpoint = torch.load(checkpoint_path, weights_only=False,
                            map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"[OK] Model loaded from {checkpoint_path} "
          f"(Epoch {checkpoint['epoch']}, "
          f"Val Loss: {checkpoint['val_loss']:.4f})")

    return model


# ==========================================
# [DONE] 8. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    run_clear_training()
