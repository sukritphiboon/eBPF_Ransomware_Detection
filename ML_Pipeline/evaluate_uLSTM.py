import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# --- CONFIGURATION ---
MODEL_PATH = "./models/ulstm_production.pth"
TEST_DATA_DIR = "./dataset_final_for_ai" 
SEQUENCE_LENGTH = 50
FEATURES_COUNT = 5
HIDDEN_SIZE = 64
NUM_LAYERS = 2

# ตั้งค่าความอ่อนไหวของ AI (0.5 คือจุดกึ่งกลางมาตรฐานของการตัดสินใจ)
DETECTION_THRESHOLD = 0.5 
BATCH_SIZE = 256 # เร่งความเร็วในการทำ Simulation

# ---------------------------------------------------------
# 1. Model Architecture (ต้องเหมือนกับตอน Train)
# ---------------------------------------------------------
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

# ---------------------------------------------------------
# 2. True EDR Real-time Simulation Logic
# ---------------------------------------------------------
def simulate_edr_realtime(file_path, model, device):
    """
    จำลองการทำงานแบบ EDR (Endpoint Detection and Response) ในโลกความเป็นจริง
    ประเมินผลตามลำดับเวลาจริง (Chronological) ครอบคลุมทุก Thread (PID) พร้อมกัน
    """
    try:
        df = pd.read_parquet(file_path)
        if df.empty: return None
        
        # กรองเอาเฉพาะข้อมูลที่มี OpCode (ทิ้งบรรทัดแปลกปลอม)
        df = df.dropna(subset=['OpCode', 'Process ID', 'Timestamp']).copy()
        
        # ถ้ารอบนี้ไม่มีมัลแวร์เลย (Label 0 ล้วน) ให้ข้าม เพราะเรากำลังหา MDR ของมัลแวร์
        if df['Label'].sum() == 0:
            return None
            
        # 1. Feature Engineering (ต้องเป๊ะเหมือนตอน Train)
        df = df.sort_values(by=['Process ID', 'Timestamp'])
        df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
        df['Path Name'] = df['Path Name'].fillna('')
        df['Path_Depth'] = df['Path Name'].astype(str).str.count('/')
        df['Ext_Length'] = df['Path Name'].astype(str).apply(lambda x: len(os.path.splitext(str(x))[1]))
        df['Size_Log'] = np.log1p(df['Size (Bytes)'])
        
        features = ['OpCode', 'Time_Delta', 'Size_Log', 'Path_Depth', 'Ext_Length']
        all_sequences = []
        
        # 2. สร้างหน้าต่างข้อมูล (Sliding Window) ของทุกโปรเซส
        for pid, group in df.groupby('Process ID'):
            if len(group) < SEQUENCE_LENGTH:
                continue
                
            values = group[features].values
            timestamps = group['Timestamp'].values
            
            # Step=1 เพื่อจำลองการเฝ้าระวังแบบ Real-time ทุกๆ 1 คำสั่ง (ไม่มีการข้าม)
            for i in range(len(values) - SEQUENCE_LENGTH + 1):
                window_X = values[i : i + SEQUENCE_LENGTH]
                end_ts = timestamps[i + SEQUENCE_LENGTH - 1] # เวลาที่หน้าต่างนี้สมบูรณ์
                all_sequences.append((end_ts, window_X))
                
        if not all_sequences:
            return None
            
        # 3. เรียงลำดับหน้าต่างทั้งหมดตาม "เวลา" (Chronological Order)
        # นี่คือเคล็ดลับที่ทำให้เราจำลองเสมือนว่า AI ยืนเฝ้าอยู่หน้า Kernel จริงๆ
        all_sequences.sort(key=lambda x: x[0])
        
        detected = False
        detection_ts = float('inf')
        
        # 4. ประเมินผลทีละ Batch เพื่อความรวดเร็ว
        for i in range(0, len(all_sequences), BATCH_SIZE):
            batch = all_sequences[i : i + BATCH_SIZE]
            batch_X = [x[1] for x in batch]
            batch_ts = [x[0] for x in batch]
            
            tensor_X = torch.tensor(np.array(batch_X), dtype=torch.float32).to(device)
            
            with torch.no_grad():
                preds = model(tensor_X).squeeze(-1).cpu().numpy()
                
            # หาจุดที่ AI มั่นใจเกิน Threshold เป็น "ครั้งแรก"
            detections = np.where(preds >= DETECTION_THRESHOLD)[0]
            if len(detections) > 0:
                detected = True
                first_det_idx = detections[0]
                detection_ts = batch_ts[first_det_idx]
                break # 🚨 สั่ง Kill Process มัลแวร์! หยุดการทำลายล้างทันที
                
        # 5. คำนวณความเสียหาย (Data Loss Calculation)
        # รวมขนาดไฟล์ (Bytes) ที่ถูกสั่งเขียน/เปลี่ยนชื่อ โดยมัลแวร์
        malware_writes = df[(df['Label'] == 1) & (df['OpCode'].isin([1, 5]))]
        
        if detected:
            # ถ้าจับได้ นับความเสียหายที่เกิดขึ้น "ก่อนหรือเท่ากับ" วินาทีที่โดนจับ
            damage_df = malware_writes[malware_writes['Timestamp'] <= detection_ts]
        else:
            # ถ้าพลาด (Missed) มัลแวร์ทำลายจนจบ
            damage_df = malware_writes
            
        damage_mb = damage_df['Size (Bytes)'].sum() / (1024 * 1024)
        
        return {
            'Run_Name': os.path.basename(os.path.dirname(file_path)),
            'Detected': detected,
            'Damage_MB': damage_mb
        }

    except Exception as e:
        print(f"Error processing {os.path.basename(file_path)}: {e}")
        return None

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ไม่พบโมเดลที่ {MODEL_PATH} กรุณารัน train_ulstm_production.py ก่อนครับ")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = uLSTM_Detector(FEATURES_COUNT, HIDDEN_SIZE, NUM_LAYERS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ โหลดโมเดล uLSTM สำเร็จ! เข้าสู่โหมดจำลองการตรวจจับ (Threshold: {DETECTION_THRESHOLD})")

    test_files = glob.glob(os.path.join(TEST_DATA_DIR, "**/recording*.parquet"), recursive=True)
    malware_files = [f for f in test_files if "Benign_Only" not in f]
    
    if not malware_files:
        print("❌ ไม่พบไฟล์ทดสอบมัลแวร์")
        return
        
    print(f"[*] พบรอบการทดสอบมัลแวร์ทั้งหมด {len(malware_files)} รอบการโจมตี (Attacks)")
    
    all_mbd = []
    missed_count = 0
    total_attacks = 0

    for f in tqdm(malware_files, desc="Running EDR Simulation"):
        res = simulate_edr_realtime(f, model, device)
        if res:
            total_attacks += 1
            if res['Detected']:
                all_mbd.append(res['Damage_MB'])
            else:
                missed_count += 1
                all_mbd.append(res['Damage_MB'])

    # สรุปผล
    print("\n" + "="*60)
    print("🏆 FINAL THESIS METRICS (EDR Real-time Simulation)")
    print("="*60)
    
    if total_attacks == 0:
        print("ไม่มีข้อมูลรอบมัลแวร์ให้ประเมินผล")
        return

    mdr = (missed_count / total_attacks) * 100
    avg_mbd = np.mean(all_mbd) if all_mbd else 0
    mbd3 = np.percentile(all_mbd, 75) if all_mbd else 0

    print(f"📊 Total Malware Attacks Tested : {total_attacks} ครั้ง (Rounds)")
    print(f"🛡️ Missed Detection Rate (MDR)    : {mdr:.2f}% (มัลแวร์หลุดรอดไปได้ {missed_count} ครั้ง)")
    print(f"📉 Average Data Loss (MBD_Mean)   : {avg_mbd:.4f} MB")
    print(f"🚨 Worst-Case Loss (MBD_3)        : {mbd3:.4f} MB (เทียบกับ Table 3 ของ CLEAR)")
    print("="*60)
    if mbd3 < 100:
        print("💡 ผลลัพธ์ยอดเยี่ยม! MBD_3 ต่ำกว่า 100 MB แสดงว่าระบบคุณหยุดมัลแวร์ได้เร็วกว่ามาตรฐานเดิมอย่างมีนัยสำคัญ!")
    else:
        print("💡 อาจต้องเพิ่ม SEQUENCE_LENGTH หรือปรับ Threshold หาก MBD_3 สูงเกินไป")

if __name__ == "__main__":
    main()