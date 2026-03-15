import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# ⚙️ 1. CONFIGURATION
# ==========================================
DATA_DIR = "./dataset_final_for_ai"  
MODEL_SAVE_PATH = "best_clear_ulstm.pth"
UNSEEN_MALWARE = "BlackBasta"

# Hyperparameters
CHUNK_SIZE = 100      # จำนวน Token ต่อการอัปเดตน้ำหนัก 1 ครั้ง (เท่ากับ 50 คำสั่ง I/O)
BATCH_SIZE = 1        # ประมวลผลทีละ 1 Process เพื่อรักษา State ความจำอย่างสมบูรณ์
EPOCHS = 10           
LEARNING_RATE = 0.001 
VOCAB_SIZE = 1024     # 10-bit Token (0 - 1023)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 CLEAR TOKENIZED STATEFUL uLSTM on Device: {DEVICE}")

READ_OPCODE = 0
WRITE_OPCODE = 1

# ==========================================
# 🛠️ 2. PRE-PROCESSING (Bitwise Quantization)
# ==========================================
def preprocess_and_tokenize(df):
    """
    รับ DataFrame ดิบ คำนวณ I/O Pattern และแปลงเป็น 10-bit Tokens
    ส่งคืน numpy array ของ Tokens ล้วนๆ
    """
    # 1. คำนวณ I/O Patterns
    df['Prev_OpCode'] = df['OpCode'].shift(1)
    df['Prev_Timestamp'] = df['Timestamp'].shift(1)
    
    df['Lapse'] = (df['Timestamp'] - df['Prev_Timestamp']).fillna(0.0)
    df['WaR'] = ((df['Prev_OpCode'] == READ_OPCODE) & (df['OpCode'] == WRITE_OPCODE)).astype(int)
    df['RaR'] = ((df['Prev_OpCode'] == READ_OPCODE) & (df['OpCode'] == READ_OPCODE)).astype(int)
    df['RaW'] = ((df['Prev_OpCode'] == WRITE_OPCODE) & (df['OpCode'] == READ_OPCODE)).astype(int)
    df.fillna(0, inplace=True)
    
    # 2. Quantization (บีบอัดค่าให้อยู่ในกรอบ Bit ที่กำหนด)
    # delta_t (4 bits: 0-15) - ใช้ Log scale ของ ms
    delta_t = np.clip(np.log2(df['Lapse'].values * 1000 + 1), 0, 15).astype(np.int64)
    
    # size (4 bits: 0-15) - ใช้ Log scale ของ Byte
    size = np.clip(np.log2(df['Size (Bytes)'].values + 1), 0, 15).astype(np.int64)
    
    # opcode (1 bit: 0-1)
    opcode = np.clip(df['OpCode'].values, 0, 1).astype(np.int64)
    
    # offset (จำลอง 6 bits โดยแบ่งเป็น MSB 4 bits และ LSB 2 bits)
    offsets = (df['Offset (Bytes)'].fillna(0).values / 4096).astype(np.int64) # แปลงเป็น Page unit
    offset_msb = np.clip((offsets >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip(offsets & 0x3, 0, 3).astype(np.int64)
    
    # auxiliary (3 bits: 0-7) - นำ WaR(bit0), RaR(bit1), RaW(bit2) มารวมกัน
    auxiliary = (df['WaR'].values | (df['RaR'].values << 1) | (df['RaW'].values << 2)).astype(np.int64) & 0x7

    # 3. Bitwise Operations สำหรับสร้าง Token (10-bit)
    token1 = (0 << 9) | (delta_t << 5) | (size << 1) | opcode
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    # 4. Flatten Tokens (สลับ Token1, Token2)
    tokens = np.empty((len(delta_t) * 2,), dtype=np.int64)
    tokens[0::2] = token1
    tokens[1::2] = token2

    return tokens

# ==========================================
# 📦 3. DATASET (Return Process-Level Data)
# ==========================================
class ProcessLevelDataset(Dataset):
    def __init__(self, file_list, is_train=True):
        self.process_tokens = []
        self.labels = []
        
        for f in tqdm(file_list, desc="Extracting Process Tokens"):
            try:
                df = pd.read_parquet(f, columns=['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Offset (Bytes)', 'Label'])
                if df.empty: continue
                
                df = df.sort_values(by=['Process ID', 'Timestamp'])
                
                for pid, group in df.groupby('Process ID'):
                    lbl = 1.0 if group['Label'].max() > 0 else 0.0
                    
                    # ดาวน์แซมเปิลเฉพาะตอน Train ป้องกัน Class Imbalance
                    if is_train and len(group) > 5000 and lbl == 0.0:
                        group = group.iloc[:5000] # ตัดให้คนดีไม่ยาวเกินไป
                        
                    tokens = preprocess_and_tokenize(group)
                    
                    # ข้ามโปรเซสที่สั้นเกินไป
                    if len(tokens) < 10: 
                        continue
                        
                    self.process_tokens.append(torch.tensor(tokens, dtype=torch.long))
                    self.labels.append(torch.tensor(lbl, dtype=torch.float32))
                    
                del df
                gc.collect()
            except Exception as e:
                pass

        print(f"✅ สร้าง Dataset สำเร็จ: {len(self.labels)} Processes")

    def __len__(self):
        return len(self.process_tokens)

    def __getitem__(self, idx):
        # คืนค่า Token "ทั้งหมด" ของโปรเซสนั้นๆ (ความยาวไม่เท่ากัน)
        return self.process_tokens[idx], self.labels[idx]

# ==========================================
# 🧠 4. STATEFUL uLSTM ARCHITECTURE
# ==========================================
class Clear_uLSTM(nn.Module):
    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64):
        super(Clear_uLSTM, self).__init__()
        
        # เลเยอร์แรก: ฝังคำศัพท์ 1024 คำ
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)
        
        # เลเยอร์กลาง: LSTM รับข้อมูลจาก Embedding ล้วนๆ (ไม่มี Continuous size)
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_size, num_layers=1, batch_first=True)
        
        # เลเยอร์ท้าย: FC & Sigmoid สำหรับตัดสินใจ
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, hidden=None):
        # x shape: (Batch=1, Chunk_Size)
        emb = self.embedding(x)
        
        # ส่ง hidden state จากรอบที่แล้วเข้ามาด้วย! (หัวใจของ Stateful)
        out, hidden = self.lstm(emb, hidden)
        
        # ดึงผลลัพธ์จาก Time-step สุดท้ายของ Chunk นี้
        last_step_out = out[:, -1, :]
        logits = self.fc(last_step_out)
        
        # ห้ามใช้ Sigmoid ซ้อนถ้า Loss เป็น BCEWithLogitsLoss
        return logits.squeeze(-1), hidden

# ==========================================
# 🚀 5. MAIN TRAINING LOOP (TBPTT)
# ==========================================
def run_clear_training():
    # แบ่งข้อมูล LOFO
    all_files = glob.glob(os.path.join(DATA_DIR, "**", "*.parquet"), recursive=True)
    benign_files = [f for f in all_files if "Benign" in f]
    b_train, b_test = train_test_split(benign_files, test_size=0.2, random_state=42)
    
    unseen_files = [f for f in all_files if UNSEEN_MALWARE in f]
    other_malware = [f for f in all_files if "Benign" not in f and UNSEEN_MALWARE not in f]
    
    train_files = b_train + other_malware
    test_files = b_test + unseen_files

    print("\n📦 โหลด Train Dataset...")
    train_ds = ProcessLevelDataset(train_files, is_train=True)
    print("\n📦 โหลด Test Dataset...")
    test_ds = ProcessLevelDataset(test_files, is_train=False)

    # Batch Size = 1 (ทำทีละโปรเซส)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = Clear_uLSTM(VOCAB_SIZE, embed_dim=128, hidden_size=64).to(DEVICE)
    
    # คำนวณ Class Weight
    num_benign = sum(1 for lbl in train_ds.labels if lbl == 0)
    num_malware = sum(1 for lbl in train_ds.labels if lbl == 1)
    weight_ratio = max(1.0, float((num_benign / (num_malware + 1e-5)) / 2.0))
    pos_weight = torch.tensor([weight_ratio], dtype=torch.float32).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print("\n🔥 เริ่มเทรนโมเดลด้วยเทคนิค TBPTT (Infinite Context)...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        # วนลูปทีละ 1 โปรเซส
        for tokens, label in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            tokens, label = tokens.to(DEVICE), label.to(DEVICE)
            
            # เริ่มต้นโปรเซสใหม่ ความจำต้องรีเซ็ต (None)
            hidden = None 
            seq_len = tokens.size(1)
            
            # หั่นโปรเซสยาวๆ เป็น Chunk สั้นๆ (TBPTT)
            for i in range(0, seq_len, CHUNK_SIZE):
                chunk = tokens[:, i:i+CHUNK_SIZE]
                
                optimizer.zero_grad()
                logits, hidden = model(chunk, hidden)
                
                loss = criterion(logits, label)
                loss.backward()
                optimizer.step()
                
                # ตัดการเชื่อมต่อของกราฟ (Detach) ป้องกัน Memory Leak 
                # แต่ยังคงเก็บ "ความจำ (Values)" ไว้ส่งต่อให้ Chunk ถัดไป!
                hidden = (hidden[0].detach(), hidden[1].detach())
                
                train_loss += loss.item()

        # --- Validation Phase ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for tokens, label in test_loader:
                tokens, label = tokens.to(DEVICE), label.to(DEVICE)
                hidden = None
                seq_len = tokens.size(1)
                
                # วิ่งจนจบโปรเซส แล้วเอาการตัดสินใจใน Chunk สุดท้าย
                for i in range(0, seq_len, CHUNK_SIZE):
                    chunk = tokens[:, i:i+CHUNK_SIZE]
                    logits, hidden = model(chunk, hidden)
                
                loss = criterion(logits, label)
                val_loss += loss.item()
                
                pred = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (pred == label).sum().item()
                val_total += 1
                
                if epoch == EPOCHS - 1: # เก็บผลรอบสุดท้าย
                    all_preds.append(int(pred.item()))
                    all_labels.append(int(label.item()))
                
        print(f"📈 Epoch {epoch+1} | Zero-Day Acc: {(val_correct/val_total)*100:.2f}%")

    print("\n" + "="*50)
    print(f"📊 FINAL ZERO-DAY REPORT (CLEAR METHOD: {UNSEEN_MALWARE})")
    print("="*50)
    print(classification_report(all_labels, all_preds, target_names=["Benign", "Zero-Day"]))

if __name__ == "__main__":
    run_clear_training()