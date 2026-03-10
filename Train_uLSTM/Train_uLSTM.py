import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
# ชี้ไปที่โฟลเดอร์ข้อมูลที่ผ่านการตรวจสอบแล้วของคุณ
DATASET_DIR = "./dataset_final_for_ai" 
SEQUENCE_LENGTH = 50
FEATURES_COUNT = 5

# Hyperparameters
HIDDEN_SIZE = 64
NUM_LAYERS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 10  # เทรน 10 รอบเพื่อให้ AI เรียนรู้ได้ลึกขึ้น

# จำกัดจำนวนหน้าต่าง (Sequences) ต่อไฟล์ เพื่อป้องกัน RAM เต็ม
MAX_SEQS_PER_FILE = 2000 

# ---------------------------------------------------------
# 1. PyTorch Dataset & Model
# ---------------------------------------------------------
class IODataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class uLSTM_Detector(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(uLSTM_Detector, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] # ใช้ผลลัพธ์ของคำสั่งสุดท้ายใน sequence
        out = self.fc1(out)
        out = self.relu(out)
        return self.sigmoid(self.fc2(out))

# ---------------------------------------------------------
# 2. Data Loading & Feature Engineering
# ---------------------------------------------------------
def process_single_file(file_path):
    """สกัดฟีเจอร์และสร้าง Sequence จาก 1 ไฟล์ Parquet"""
    try:
        df = pd.read_parquet(file_path)
        if df.empty: return [], []
        
        # กรองเอาเฉพาะข้อมูลที่มี OpCode (ทิ้งบรรทัดแปลกปลอม)
        df = df.dropna(subset=['OpCode', 'Process ID', 'Timestamp']).copy()
        
        # 1. Feature Engineering
        df = df.sort_values(by=['Process ID', 'Timestamp'])
        df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
        
        # [FIXED] อุดรอยรั่วค่าว่าง (NaN) ป้องกัน Error float
        df['Path Name'] = df['Path Name'].fillna('')
        df['Path_Depth'] = df['Path Name'].astype(str).str.count('/')
        df['Ext_Length'] = df['Path Name'].astype(str).apply(lambda x: len(os.path.splitext(str(x))[1]))
        df['Size_Log'] = np.log1p(df['Size (Bytes)'])
        
        features = ['OpCode', 'Time_Delta', 'Size_Log', 'Path_Depth', 'Ext_Length']
        
        X_local, y_local = [], []
        
        # 2. Sequential Windowing (จัดกลุ่มทีละ 50 คำสั่งตาม PID)
        for pid, group in df.groupby('Process ID'):
            if len(group) < SEQUENCE_LENGTH: continue
            
            values = group[features].values
            labels = group['Label'].values
            
            # Step size = 5 เพื่อขยับหน้าต่างทีละ 5 คำสั่ง
            for i in range(0, len(values) - SEQUENCE_LENGTH + 1, 5):
                X_local.append(values[i : i + SEQUENCE_LENGTH])
                y_local.append(labels[i + SEQUENCE_LENGTH - 1])
                
                # หยุดถ้าดึงข้อมูลจากไฟล์นี้เยอะเกินไปแล้ว (ป้องกัน OOM)
                if len(X_local) >= MAX_SEQS_PER_FILE: break
            if len(X_local) >= MAX_SEQS_PER_FILE: break
            
        return X_local, y_local
    except Exception as e:
        print(f"\n[!] Error processing {os.path.basename(file_path)}: {e}")
        return [], []

def prepare_balanced_data():
    print(f"[*] กำลังสแกนหาไฟล์ Parquet ใน {DATASET_DIR}...")
    all_files = glob.glob(os.path.join(DATASET_DIR, "**", "recording*.parquet"), recursive=True)
    
    if not all_files:
        print("❌ ไม่พบไฟล์ข้อมูล กรุณาตรวจสอบ Path")
        return None, None
        
    print(f"[*] พบไฟล์ทั้งหมด {len(all_files)} ไฟล์ เริ่มสกัด Features...")
    
    X_all, y_all = [], []
    for f in tqdm(all_files, desc="Extracting Sequences"):
        x_f, y_f = process_single_file(f)
        X_all.extend(x_f)
        y_all.extend(y_f)
        
    X_all, y_all = np.array(X_all), np.array(y_all)
    
    # --- Data Balancing (Undersampling) ---
    # ทำให้จำนวนข้อมูล Benign (0) และ Malware (1) เท่ากัน เพื่อไม่ให้ AI ลำเอียง
    idx_0 = np.where(y_all == 0)[0]
    idx_1 = np.where(y_all == 1)[0]
    
    min_len = min(len(idx_0), len(idx_1))
    if min_len == 0:
        print("❌ ข้อมูลไม่สมดุลอย่างรุนแรง (ขาด Class ใด Class หนึ่ง)")
        return X_all, y_all
        
    print(f"\n[*] ก่อน Balance: Benign={len(idx_0):,}, Malware={len(idx_1):,}")
    
    # สุ่มเลือกให้เท่ากับคลาสที่น้อยกว่า
    np.random.seed(42)
    idx_0_bal = np.random.choice(idx_0, min_len, replace=False)
    idx_1_bal = np.random.choice(idx_1, min_len, replace=False)
    
    balanced_indices = np.concatenate([idx_0_bal, idx_1_bal])
    np.random.shuffle(balanced_indices)
    
    X_bal = X_all[balanced_indices]
    y_bal = y_all[balanced_indices]
    
    print(f"[*] หลัง Balance: นำข้อมูลไปใช้เทรนทั้งหมด {len(y_bal):,} Sequences (50/50)")
    return X_bal, y_bal

# ---------------------------------------------------------
# 3. Main Training Engine
# ---------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[🚀] AI Computing Device: {device}")

    X, y = prepare_balanced_data()
    if X is None or len(X) == 0: return
    
    # แบ่งข้อมูล Train 80% / Test 20%
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    train_loader = DataLoader(IODataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(IODataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = uLSTM_Detector(FEATURES_COUNT, HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n" + "="*60)
    print("🧠 เริ่มต้นกระบวนการฝึกสอน uLSTM (Training Phase)")
    print("="*60)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        for batch_X, batch_y in pbar:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        # Evaluation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(device)
                outputs = model(batch_X).cpu()
                predicted = (outputs >= 0.5).float()
                
                y_true.extend(batch_y.numpy())
                y_pred.extend(predicted.numpy())
                
        # แสดงผลท้าย Epoch
        cr = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        acc = cr['accuracy'] * 100
        print(f"🎯 Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {running_loss/len(train_loader):.4f} | Val Accuracy: {acc:.2f}%")

    print("\n" + "="*60)
    print("📊 FINAL MODEL REPORT (รายงานผลความแม่นยำ)")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=["Benign (0)", "Malware (1)"]))
    
    print("\nConfusion Matrix (แถว=ความจริง, คอลัมน์=สิ่งที่ทาย):")
    cm = confusion_matrix(y_true, y_pred)
    print(f"  True Benign  ทายถูก: {cm[0][0]:,} | ทายผิดว่าเป็น Malware (False Alarm): {cm[0][1]:,}")
    print(f"  True Malware ทายผิดว่าเป็น Benign (Missed): {cm[1][0]:,} | ทายถูก: {cm[1][1]:,}")

    os.makedirs("./models", exist_ok=True)
    model_path = "./models/ulstm_production.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\n✅ บันทึกสมองกลที่เรียนรู้เสร็จแล้วไว้ที่: {model_path}")

if __name__ == "__main__":
    main()