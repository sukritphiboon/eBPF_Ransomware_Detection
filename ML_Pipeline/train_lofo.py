import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

DATASET_DIR = "./dataset_final_for_ai"
SEQUENCE_LENGTH = 50
FEATURES_COUNT = 5  

# [LOFO CONFIG] กำหนดตระกูลมัลแวร์ที่จะ "ซ่อน" ไว้เป็น Zero-day
UNSEEN_MALWARE = "IceFire" 

HIDDEN_SIZE = 64
NUM_LAYERS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 10

# กำหนด Limit แยกกันเพื่อไม่ให้ Benign แย่งที่ Malware
MAX_BENIGN_PER_FILE = 1500
MAX_MALWARE_PER_FILE = 3000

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
        out = self.fc1(out[:, -1, :])
        return self.sigmoid(self.fc2(self.relu(out)))

def process_single_file(file_path):
    try:
        df = pd.read_parquet(file_path)
        if df.empty: return [], []
        df = df.dropna(subset=['OpCode', 'Process ID', 'Timestamp']).copy()
        
        df = df.sort_values(by=['Process ID', 'Timestamp'])
        df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
        df['Path Name'] = df['Path Name'].fillna('')
        df['Path_Depth'] = df['Path Name'].astype(str).str.count('/')
        df['Ext_Length'] = df['Path Name'].astype(str).apply(lambda x: len(os.path.splitext(str(x))[1]))
        df['Size_Log'] = np.log1p(df['Size (Bytes)'])
        
        features = ['OpCode', 'Time_Delta', 'Size_Log', 'Path_Depth', 'Ext_Length']
        
        # [FIXED] แยกตะกร้าคนดีกับโจร ป้องกัน Data Starvation
        malware_X, malware_y = [], []
        benign_X, benign_y = [], []
        
        for pid, group in df.groupby('Process ID'):
            if len(group) < SEQUENCE_LENGTH: continue
            
            values = group[features].values
            labels = group['Label'].values
            
            # เช็คว่ากลุ่มนี้เป็นของมัลแวร์หรือไม่
            is_malware_process = (labels == 1).any()
            
            for i in range(0, len(values) - SEQUENCE_LENGTH + 1, 5):
                seq_x = values[i : i + SEQUENCE_LENGTH]
                seq_y = labels[i + SEQUENCE_LENGTH - 1]
                
                if is_malware_process:
                    malware_X.append(seq_x)
                    malware_y.append(seq_y)
                else:
                    benign_X.append(seq_x)
                    benign_y.append(seq_y)

        # จัดการ Limit แยกกัน (สุ่มเลือกถ้าเกินกำหนดเพื่อกัน RAM เต็ม)
        if len(benign_X) > MAX_BENIGN_PER_FILE:
            idx = np.random.choice(len(benign_X), MAX_BENIGN_PER_FILE, replace=False)
            benign_X = [benign_X[i] for i in idx]
            benign_y = [benign_y[i] for i in idx]
            
        if len(malware_X) > MAX_MALWARE_PER_FILE:
            idx = np.random.choice(len(malware_X), MAX_MALWARE_PER_FILE, replace=False)
            malware_X = [malware_X[i] for i in idx]
            malware_y = [malware_y[i] for i in idx]

        return malware_X + benign_X, malware_y + benign_y
    except: return [], []

def prepare_lofo_data():
    all_files = glob.glob(os.path.join(DATASET_DIR, "**", "recording*.parquet"), recursive=True)
    
    train_files, test_files = [], []
    for f in all_files:
        if UNSEEN_MALWARE in f: test_files.append(f)
        else: train_files.append(f)
            
    print(f"[*] พบ Train Files (Known): {len(train_files)} | Test Files (Unseen {UNSEEN_MALWARE}): {len(test_files)}")
    
    X_tr, y_tr = [], []
    for f in tqdm(train_files, desc="Extracting Train"):
        x_f, y_f = process_single_file(f)
        X_tr.extend(x_f); y_tr.extend(y_f)
        
    X_ts, y_ts = [], []
    for f in tqdm(test_files, desc="Extracting Test"):
        x_f, y_f = process_single_file(f)
        X_ts.extend(x_f); y_ts.extend(y_f)
        
    X_tr, y_tr = np.array(X_tr), np.array(y_tr)
    X_ts, y_ts = np.array(X_ts), np.array(y_ts)
    
    # Balance Train Set
    idx_0 = np.where(y_tr == 0)[0]
    idx_1 = np.where(y_tr == 1)[0]
    
    print(f"\n[*] สถิติ Train Set ก่อน Balance: Benign={len(idx_0):,}, Malware={len(idx_1):,}")
    min_len = min(len(idx_0), len(idx_1))
    if min_len == 0:
        print("❌ Error: ข้อมูล Train ขาด Class ใด Class หนึ่ง")
        return [], [], [], []
        
    np.random.seed(42)
    idx_0_bal = np.random.choice(idx_0, min_len, replace=False)
    idx_1_bal = np.random.choice(idx_1, min_len, replace=False)
    bal_idx = np.concatenate([idx_0_bal, idx_1_bal])
    np.random.shuffle(bal_idx)
    
    X_tr_bal, y_tr_bal = X_tr[bal_idx], y_tr[bal_idx]
    
    # เพิ่ม Benign เข้าไปใน Test Set เพื่อให้สมจริง (ใช้ Benign ที่เหลือจากการ Balance)
    unused_benign = np.setdiff1d(idx_0, idx_0_bal)
    if len(unused_benign) > 0:
        # ใส่ Benign เข้า Test Set ให้เท่ากับจำนวนมัลแวร์ใน Test
        test_malware_count = np.sum(y_ts == 1)
        sample_size = min(len(unused_benign), test_malware_count * 2) 
        if sample_size > 0:
            test_benign_idx = np.random.choice(unused_benign, sample_size, replace=False)
            X_ts = np.concatenate([X_ts, X_tr[test_benign_idx]])
            y_ts = np.concatenate([y_ts, y_tr[test_benign_idx]])
    
    print(f"[*] สรุปข้อมูล Training: {len(y_tr_bal):,} seqs (Known Malware + Benign)")
    print(f"[*] สรุปข้อมูล Testing : {len(y_ts):,} seqs ({UNSEEN_MALWARE} + Benign)")
    
    return X_tr_bal, y_tr_bal, X_ts, y_ts

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    X_train, y_train, X_test, y_test = prepare_lofo_data()
    if len(X_train) == 0 or len(X_test) == 0: return
    
    train_loader = DataLoader(IODataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(IODataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = uLSTM_Detector(FEATURES_COUNT, HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\n🧠 เริ่มต้น Leave-One-Family-Out (Zero-day Test: {UNSEEN_MALWARE})")
    for epoch in range(EPOCHS):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        correct, total = 0, 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                outputs = model(batch_X.to(device)).cpu()
                predicted = (outputs >= 0.5).float()
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
                y_true.extend(batch_y.numpy())
                y_pred.extend(predicted.numpy())
                
        print(f"🎯 Epoch [{epoch+1}/{EPOCHS}] | Test Accuracy (on Unseen {UNSEEN_MALWARE}): {100*correct/total:.2f}%")

    print("\n" + "="*60)
    print(f"📊 FINAL ZERO-DAY REPORT (เป้าหมาย: {UNSEEN_MALWARE})")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=["Benign (0)", f"Unseen {UNSEEN_MALWARE} (1)"]))

if __name__ == "__main__":
    main()