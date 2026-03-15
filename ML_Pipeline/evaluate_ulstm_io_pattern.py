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

# ==========================================
# ⚙️ CONFIGURATION (การตั้งค่า)
# ==========================================
DATA_DIR = "./dataset_final_for_ai"  
MODEL_SAVE_PATH = "best_ulstm_io_pattern_model.pth"

# ⚠️ ตั้งค่า OpCode ให้ตรงกับระบบ eBPF ของคุณ
READ_OPCODE = 0   # สมมติให้ 0 คือการอ่าน (vfs_read)
WRITE_OPCODE = 1  # สมมติให้ 1 คือการเขียน (vfs_write)

# Hyperparameters
SEQ_LEN = 50          
BATCH_SIZE = 512      
EPOCHS = 10           
LEARNING_RATE = 0.001 
HIDDEN_SIZE = 64      
NUM_LAYERS = 1        

# โควต้า (ป้องกัน Class Imbalance)
MAX_SEQS_PER_PID_BENIGN = 50   
MAX_SEQS_PER_PID_MALWARE = 500 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training on Device: {DEVICE} (I/O Pattern Mode)")

# ==========================================
# 📊 DATASET & DATALOADER (คำนวณ I/O สด)
# ==========================================
class RansomwareSequenceDataset(Dataset):
    def __init__(self, file_list, seq_len=50):
        self.seq_len = seq_len
        self.sequences = []
        self.labels = []
        
        for f in tqdm(file_list, desc="Building Sequences"):
            try:
                # โหลดเฉพาะคอลัมน์สำคัญ (ไม่เอา Path แล้ว!)
                df = pd.read_parquet(f, columns=['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Label'])
                if df.empty: continue
                
                # เรียงลำดับเวลาตาม Process
                df = df.sort_values(by=['Process ID', 'Timestamp'])
                
                # ----------------------------------------------------
                # 🧠 I/O PATTERN CALCULATION LOGIC (หัวใจสำคัญของงานวิจัย)
                # ----------------------------------------------------
                # 1. เลื่อนดูอดีต 1 ก้าว
                df['Prev_OpCode'] = df.groupby('Process ID')['OpCode'].shift(1)
                df['Prev_Timestamp'] = df.groupby('Process ID')['Timestamp'].shift(1)
                
                # 2. คำนวณความห่างของเวลา (Lapse รวม)
                df['Lapse'] = (df['Timestamp'] - df['Prev_Timestamp']).fillna(0.0).astype(np.float32)
                
                # 3. สร้าง Flag พฤติกรรม (WaR, RaR, WaW, RaW)
                df['WaR'] = ((df['Prev_OpCode'] == READ_OPCODE) & (df['OpCode'] == WRITE_OPCODE)).astype(np.float32)
                df['RaR'] = ((df['Prev_OpCode'] == READ_OPCODE) & (df['OpCode'] == READ_OPCODE)).astype(np.float32)
                df['WaW'] = ((df['Prev_OpCode'] == WRITE_OPCODE) & (df['OpCode'] == WRITE_OPCODE)).astype(np.float32)
                df['RaW'] = ((df['Prev_OpCode'] == WRITE_OPCODE) & (df['OpCode'] == READ_OPCODE)).astype(np.float32)
                
                # 4. คำนวณ Lapse เฉพาะเจาะจงแต่ละพฤติกรรม
                df['WaR_Lapse'] = df['WaR'] * df['Lapse']
                df['RaR_Lapse'] = df['RaR'] * df['Lapse']
                df['WaW_Lapse'] = df['WaW'] * df['Lapse']
                df['RaW_Lapse'] = df['RaW'] * df['Lapse']
                
                # เคลียร์ค่าว่างที่เกิดจากการ Shift บรรทัดแรก
                df.fillna(0, inplace=True)
                
                # แปลง Size เป็น Log scale
                df['Size_Log'] = np.log1p(df['Size (Bytes)'].values).astype(np.float32)
                df['OpCode'] = df['OpCode'].clip(lower=0, upper=14).astype(np.float32)
                # ----------------------------------------------------
                
                grouped = df.groupby('Process ID')
                for _, group in grouped:
                    # ฟีเจอร์ทั้งหมด 10 ตัว (Continuous = 9, Categorical = 1)
                    features = ['OpCode', 'Size_Log', 'Lapse', 
                                'WaR', 'RaR', 'WaW', 'RaW', 
                                'WaR_Lapse', 'RaR_Lapse', 'WaW_Lapse', 'RaW_Lapse']
                    events = group[features].values
                    lbls = group['Label'].values
                    
                    pid_seqs = []
                    pid_lbls = []
                    is_malware_pid = lbls.max() > 0
                    
                    for i in range(0, len(events) - self.seq_len + 1, self.seq_len):
                        seq = events[i : i + self.seq_len]
                        seq_label = 1.0 if lbls[i : i + self.seq_len].max() > 0 else 0.0
                        pid_seqs.append(seq)
                        pid_lbls.append(seq_label)
                    
                    max_limit = MAX_SEQS_PER_PID_MALWARE if is_malware_pid else MAX_SEQS_PER_PID_BENIGN
                    if len(pid_seqs) > max_limit:
                        np.random.seed(42)
                        indices = np.random.choice(len(pid_seqs), max_limit, replace=False)
                        pid_seqs = [pid_seqs[idx] for idx in indices]
                        pid_lbls = [pid_lbls[idx] for idx in indices]

                    self.sequences.extend(pid_seqs)
                    self.labels.extend(pid_lbls)
                        
                del df
                gc.collect()
            except Exception as e:
                pass 

        self.sequences = torch.tensor(np.array(self.sequences, dtype=np.float32))
        self.labels = torch.tensor(np.array(self.labels, dtype=np.float32))
        
        print(f"✅ สร้าง Sequences สำเร็จ: {len(self.sequences):,} ท่อน")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# ==========================================
# 🧠 MODEL ARCHITECTURE
# ==========================================
class uLSTMClassifier(nn.Module):
    # ปรับ continuous_size เป็น 10 (Size_Log, Lapse, WaR, RaR, WaW, RaW, และอีก 4 Lapses)
    def __init__(self, continuous_size=10, num_opcodes=15, embed_dim=8, hidden_size=64, num_layers=1):
        super(uLSTMClassifier, self).__init__()
        
        self.opcode_emb = nn.Embedding(num_embeddings=num_opcodes, embedding_dim=embed_dim)
        lstm_input_size = embed_dim + continuous_size
        
        self.lstm = nn.LSTM(input_size=lstm_input_size, 
                            hidden_size=hidden_size, 
                            num_layers=num_layers, 
                            batch_first=True, 
                            dropout=0.2 if num_layers > 1 else 0)
        
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        opcodes = x[:, :, 0].long()
        continuous_features = x[:, :, 1:] 
        
        emb = self.opcode_emb(opcodes)
        lstm_in = torch.cat([emb, continuous_features], dim=-1)
        
        lstm_out, _ = self.lstm(lstm_in)
        last_step_out = lstm_out[:, -1, :] 
        
        out = self.fc1(last_step_out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out.squeeze(-1)

# ==========================================
# 🚀 MAIN TRAINING LOOP
# ==========================================
def train_model():
    all_files = glob.glob(os.path.join(DATA_DIR, "**", "*recording*.parquet"), recursive=True)
    if not all_files:
        print(f"❌ ไม่พบไฟล์ข้อมูล กรุณาตรวจสอบ {DATA_DIR}")
        return
        
    train_files, test_files = train_test_split(all_files, test_size=0.2, random_state=42)
    
    print(f"\n📦 กำลังสร้าง Train Dataset...")
    train_dataset = RansomwareSequenceDataset(train_files, seq_len=SEQ_LEN)
    
    print(f"\n📦 กำลังสร้าง Validation/Test Dataset...")
    test_dataset = RansomwareSequenceDataset(test_files, seq_len=SEQ_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # ส่ง continuous_size=10 เข้าไปในโมเดล
    model = uLSTMClassifier(continuous_size=10, num_opcodes=15, embed_dim=8, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
    
    num_benign = len(train_dataset.labels) - train_dataset.labels.sum()
    num_malware = train_dataset.labels.sum()
    weight_ratio = max(1.0, float((num_benign / (num_malware + 1e-5)) / 3.0))
    pos_weight = torch.tensor([weight_ratio], dtype=torch.float32).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\n🔥 เริ่มทำการฝึกสอนโมเดลด้วย I/O Pattern...")
    
    best_val_loss = float('inf') 
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        avg_val_loss = val_loss / len(test_loader)
        val_acc = (val_correct / val_total) * 100
        print(f"📈 Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print("\n🧪 โหลดโมเดลที่ดีที่สุดมาทำการทดสอบ (Final Evaluation)...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, weights_only=True))
    model.eval()
    
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            preds = (torch.sigmoid(outputs) >= 0.5).int().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    print("\n" + "="*50)
    print("📊 CLASSIFICATION REPORT (I/O PATTERN MODEL)")
    print("="*50)
    print(classification_report(all_labels, all_preds, target_names=["Benign (0)", "Malware (1)"]))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Benign", "Malware"], yticklabels=["Benign", "Malware"])
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title('uLSTM Ransomware Detection (I/O Pattern Based)')
    plt.savefig('confusion_matrix_ulstm_io_pattern.png', dpi=300)
    print(f"💾 บันทึกรูปภาพ Confusion Matrix ไว้ที่: confusion_matrix_ulstm_io_pattern.png")

if __name__ == "__main__":
    train_model()