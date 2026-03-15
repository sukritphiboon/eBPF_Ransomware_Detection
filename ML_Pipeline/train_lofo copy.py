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
# ⚙️ CONFIGURATION 
# ==========================================
DATA_DIR = "./dataset_final_for_ai"  
MODEL_SAVE_PATH = "ulstm_zeroday_model.pth"

# 🎯 เป้าหมาย Zero-day (เปลี่ยนชื่อได้ตามต้องการ เช่น "Lockbit", "BlackBasta")
UNSEEN_MALWARE = "BlackBasta"

# Hyperparameters
SEQ_LEN = 50          
BATCH_SIZE = 512      
EPOCHS = 10           
LEARNING_RATE = 0.001 
HIDDEN_SIZE = 64      
NUM_LAYERS = 1        

# โควต้า (Ablation Mode)
MAX_SEQS_PER_PID_BENIGN = 50   
MAX_SEQS_PER_PID_MALWARE = 500 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 ZERO-DAY EXPERIMENT (LOFO) on Device: {DEVICE}")
print(f"🕵️ ซ่อนมัลแวร์ตระกูล: [{UNSEEN_MALWARE}] ไม่ให้ AI เห็นตอน Train!")

# ==========================================
# 📊 DATASET PREPARATION (LOFO SPLIT)
# ==========================================
# 1. จัดการข้อมูลคนดี (Benign) แยกลง Train 80% / Test 20%
benign_files = glob.glob(os.path.join(DATA_DIR, "Benign_Only", "**", "*recording*.parquet"), recursive=True)
benign_train, benign_test = train_test_split(benign_files, test_size=0.2, random_state=42)

# 2. คัดแยกมัลแวร์
unseen_files = []
other_malware_files = []

for family in os.listdir(DATA_DIR):
    family_path = os.path.join(DATA_DIR, family)
    if not os.path.isdir(family_path) or family == "Benign_Only":
        continue
        
    family_files = glob.glob(os.path.join(family_path, "**", "*recording*.parquet"), recursive=True)
    
    if family.lower() == UNSEEN_MALWARE.lower():
        unseen_files.extend(family_files)
    else:
        other_malware_files.extend(family_files)

train_files = benign_train + other_malware_files
test_files = benign_test + unseen_files

print(f"\n📁 ข้อมูล Train (Known Malware + 80% Benign) : {len(train_files)} ไฟล์")
print(f"📁 ข้อมูล Test  (UNSEEN {UNSEEN_MALWARE} + 20% Benign) : {len(test_files)} ไฟล์\n")

# ==========================================
# 📊 DATALOADER CLASS (ABLATION MODE)
# ==========================================
class RansomwareSequenceDataset(Dataset):
    def __init__(self, file_list, seq_len=50):
        self.seq_len = seq_len
        self.sequences = []
        self.labels = []
        
        for f in tqdm(file_list, desc="Building Sequences"):
            try:
                # โหลดแค่ OpCode, Timestamp, Size (ทิ้ง Path_Depth, Ext_Length)
                df = pd.read_parquet(f, columns=['Timestamp', 'Process ID', 'OpCode', 'Size (Bytes)', 'Label'])
                if df.empty: continue
                
                df = df.sort_values(by=['Process ID', 'Timestamp'])
                df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0).astype(np.float32)
                df['Size_Log'] = np.log1p(df['Size (Bytes)'].fillna(0).values).astype(np.float32)
                df['OpCode'] = df['OpCode'].clip(lower=0, upper=14).astype(np.float32)
                
                grouped = df.groupby('Process ID')
                for _, group in grouped:
                    # ใช้แค่ 3 ฟีเจอร์พฤติกรรมล้วนๆ!
                    events = group[['OpCode', 'Time_Delta', 'Size_Log']].values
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

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# ==========================================
# 🧠 MODEL ARCHITECTURE
# ==========================================
class uLSTMClassifier(nn.Module):
    # continuous_size = 2 (Time_Delta, Size_Log)
    def __init__(self, continuous_size=2, num_opcodes=15, embed_dim=8, hidden_size=64, num_layers=1):
        super(uLSTMClassifier, self).__init__()
        self.opcode_emb = nn.Embedding(num_embeddings=num_opcodes, embedding_dim=embed_dim)
        self.lstm = nn.LSTM(input_size=embed_dim + continuous_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        opcodes = x[:, :, 0].long()
        continuous_features = x[:, :, 1:] 
        emb = self.opcode_emb(opcodes)
        lstm_in = torch.cat([emb, continuous_features], dim=-1)
        lstm_out, _ = self.lstm(lstm_in)
        out = self.fc1(lstm_out[:, -1, :])
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(-1)

# ==========================================
# 🚀 MAIN TRAINING LOOP
# ==========================================
def run_lofo():
    print("📦 กำลังสร้าง Train Dataset...")
    train_dataset = RansomwareSequenceDataset(train_files, seq_len=SEQ_LEN)
    
    print("📦 กำลังสร้าง Validation/Test Dataset...")
    test_dataset = RansomwareSequenceDataset(test_files, seq_len=SEQ_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = uLSTMClassifier().to(DEVICE)
    
    # Class weights
    num_benign = len(train_dataset.labels) - train_dataset.labels.sum()
    num_malware = train_dataset.labels.sum()
    weight_ratio = max(1.0, float((num_benign / (num_malware + 1e-5)) / 3.0))
    pos_weight = torch.tensor([weight_ratio], dtype=torch.float32).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print("\n🔥 เริ่มการจำลอง Zero-Day Training...")
    best_val_loss = float('inf') 
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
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
                
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        val_acc = (val_correct / val_total) * 100
        print(f"📈 Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Zero-Day Val Loss: {avg_val_loss:.4f} | Zero-Day Acc: {val_acc:.2f}%")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print("\n🧪 โหลดโมเดลที่ดีที่สุดมาทำการทดสอบ (Final Zero-Day Evaluation)...")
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
    print(f"📊 ZERO-DAY CLASSIFICATION REPORT (UNSEEN: {UNSEEN_MALWARE})")
    print("="*50)
    print(classification_report(all_labels, all_preds, target_names=["Benign (0)", f"{UNSEEN_MALWARE} (1)"]))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=["Benign", f"Zero-Day ({UNSEEN_MALWARE})"], yticklabels=["Benign", "Zero-Day"])
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title(f'Zero-Day Detection (Unseen: {UNSEEN_MALWARE})')
    plt.savefig(f'confusion_matrix_zeroday_{UNSEEN_MALWARE.lower()}.png', dpi=300)
    print(f"💾 บันทึกรูปภาพ Confusion Matrix ไว้ที่: confusion_matrix_zeroday_{UNSEEN_MALWARE.lower()}.png")

if __name__ == "__main__":
    run_lofo()