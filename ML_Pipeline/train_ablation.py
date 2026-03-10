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

DATASET_DIR = "./dataset_final_for_ai" 
SEQUENCE_LENGTH = 50
# [ABLATION STUDY] ลดจำนวน Feature ลงเหลือ 3 ตัว (ตัด Path_Depth, Ext_Length ทิ้ง)
FEATURES_COUNT = 3  

HIDDEN_SIZE = 64
NUM_LAYERS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 10
MAX_SEQS_PER_FILE = 2000 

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
        out = out[:, -1, :] 
        out = self.fc1(out)
        out = self.relu(out)
        return self.sigmoid(self.fc2(out))

def process_single_file(file_path):
    try:
        df = pd.read_parquet(file_path)
        if df.empty: return [], []
        df = df.dropna(subset=['OpCode', 'Process ID', 'Timestamp']).copy()
        
        df = df.sort_values(by=['Process ID', 'Timestamp'])
        df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
        df['Size_Log'] = np.log1p(df['Size (Bytes)'])
        
        # [ABLATION STUDY] ใช้แค่ 3 ฟีเจอร์พื้นฐานที่สุด 
        # (พิสูจน์ว่า LSTM จับพฤติกรรม Read/Write ได้โดยไม่ต้องพึ่งพานามสกุลไฟล์)
        features = ['OpCode', 'Time_Delta', 'Size_Log']
        
        X_local, y_local = [], []
        for pid, group in df.groupby('Process ID'):
            if len(group) < SEQUENCE_LENGTH: continue
            values = group[features].values
            labels = group['Label'].values
            for i in range(0, len(values) - SEQUENCE_LENGTH + 1, 5):
                X_local.append(values[i : i + SEQUENCE_LENGTH])
                y_local.append(labels[i + SEQUENCE_LENGTH - 1])
                if len(X_local) >= MAX_SEQS_PER_FILE: break
            if len(X_local) >= MAX_SEQS_PER_FILE: break
        return X_local, y_local
    except Exception as e:
        return [], []

def prepare_balanced_data():
    all_files = glob.glob(os.path.join(DATASET_DIR, "**", "recording*.parquet"), recursive=True)
    print(f"[*] พบไฟล์ {len(all_files)} ไฟล์ เริ่มสกัด Features (โหมด Ablation 3 ฟีเจอร์)...")
    
    X_all, y_all = [], []
    for f in tqdm(all_files, desc="Extracting"):
        x_f, y_f = process_single_file(f)
        X_all.extend(x_f)
        y_all.extend(y_f)
        
    X_all, y_all = np.array(X_all), np.array(y_all)
    
    idx_0 = np.where(y_all == 0)[0]
    idx_1 = np.where(y_all == 1)[0]
    min_len = min(len(idx_0), len(idx_1))
    
    np.random.seed(42)
    idx_0_bal = np.random.choice(idx_0, min_len, replace=False)
    idx_1_bal = np.random.choice(idx_1, min_len, replace=False)
    
    balanced_indices = np.concatenate([idx_0_bal, idx_1_bal])
    np.random.shuffle(balanced_indices)
    return X_all[balanced_indices], y_all[balanced_indices]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = prepare_balanced_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    train_loader = DataLoader(IODataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(IODataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = uLSTM_Detector(FEATURES_COUNT, HIDDEN_SIZE, NUM_LAYERS).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n🧠 เริ่มต้น Ablation Study (ไม่มี Path_Depth & Ext_Length)")
    for epoch in range(EPOCHS):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                outputs = model(batch_X.to(device)).cpu()
                predicted = (outputs >= 0.5).float()
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        print(f"🎯 Epoch [{epoch+1}/{EPOCHS}] | Val Accuracy: {100*correct/total:.2f}%")

    os.makedirs("./models", exist_ok=True)
    torch.save(model.state_dict(), "./models/ulstm_ablation.pth")

if __name__ == "__main__":
    main()