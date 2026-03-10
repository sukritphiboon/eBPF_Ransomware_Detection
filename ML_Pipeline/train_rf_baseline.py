import os
import glob
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
DATASET_DIR = "./dataset_final_for_ai"
UNSEEN_MALWARE = "IceFire" # กำหนดให้เหมือน uLSTM เพื่อเทียบกันตรงๆ

def extract_aggregated_features(file_path):
    """
    สกัดฟีเจอร์แบบ "ภาพรวม" (Aggregative) ต่อ 1 Process
    นี่คือวิธีการของ Machine Learning แบบดั้งเดิม (Baseline)
    """
    try:
        df = pd.read_parquet(file_path)
        if df.empty: return []
        df = df.dropna(subset=['OpCode', 'Process ID', 'Timestamp']).copy()
        
        # Feature Engineering ขั้นต้น (เหมือน uLSTM)
        df = df.sort_values(by=['Process ID', 'Timestamp'])
        df['Time_Delta'] = df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
        df['Path Name'] = df['Path Name'].fillna('')
        df['Path_Depth'] = df['Path Name'].astype(str).str.count('/')
        df['Ext_Length'] = df['Path Name'].astype(str).apply(lambda x: len(os.path.splitext(str(x))[1]))
        df['Size_Log'] = np.log1p(df['Size (Bytes)'])
        
        process_features = []
        
        # จัดกลุ่มตาม Process ID เพื่อหาค่าทางสถิติ (Mean, Max, Ratio)
        for pid, group in df.groupby('Process ID'):
            # คัดทิ้งโปรเซสที่สั้นเกินไป (ให้ยุติธรรมกับ uLSTM ที่ใช้ Sequence 50)
            if len(group) < 50: 
                continue
                
            total_events = len(group)
            label = group['Label'].iloc[-1]
            
            # 1. สัดส่วนของ OpCode (พฤติกรรม R/W/Rename รวมๆ)
            write_ratio = (group['OpCode'] == 1).sum() / total_events
            read_ratio = (group['OpCode'] == 2).sum() / total_events
            rename_ratio = (group['OpCode'] == 5).sum() / total_events
            
            # 2. สถิติของเวลาและขนาด
            avg_time_delta = group['Time_Delta'].mean()
            std_time_delta = group['Time_Delta'].std()
            avg_size = group['Size_Log'].mean()
            
            # 3. สถิติของชื่อไฟล์
            avg_path_depth = group['Path_Depth'].mean()
            max_ext_length = group['Ext_Length'].max() # หาความยาวนามสกุลไฟล์ที่ยาวที่สุด
            
            # รวมเป็น 1 แถว (Vector) ต่อ 1 Process
            feat_vector = {
                'Write_Ratio': write_ratio,
                'Read_Ratio': read_ratio,
                'Rename_Ratio': rename_ratio,
                'Avg_Time_Delta': avg_time_delta,
                'Std_Time_Delta': std_time_delta if pd.notna(std_time_delta) else 0,
                'Avg_Size': avg_size,
                'Avg_Path_Depth': avg_path_depth,
                'Max_Ext_Length': max_ext_length,
                'Label': label
            }
            process_features.append(feat_vector)
            
        return process_features
    except:
        return []

def prepare_baseline_data():
    all_files = glob.glob(os.path.join(DATASET_DIR, "**", "recording*.parquet"), recursive=True)
    
    train_files = [f for f in all_files if UNSEEN_MALWARE not in f]
    test_files = [f for f in all_files if UNSEEN_MALWARE in f]
    
    print(f"[*] เตรียมข้อมูล Train: {len(train_files)} ไฟล์ | Test (Unseen {UNSEEN_MALWARE}): {len(test_files)} ไฟล์")
    
    train_data, test_data = [], []
    
    for f in tqdm(train_files, desc="Extracting Aggregative Train"):
        train_data.extend(extract_aggregated_features(f))
        
    for f in tqdm(test_files, desc="Extracting Aggregative Test"):
        test_data.extend(extract_aggregated_features(f))
        
    df_train = pd.DataFrame(train_data)
    df_test = pd.DataFrame(test_data)
    
    # เติม Benign ลงใน Test Set เพื่อให้มีตัวเปรียบเทียบ (สุ่มจาก Train มา 20%)
    if not df_train.empty and not df_test.empty:
        benign_pool = df_train[df_train['Label'] == 0]
        sample_size = min(len(benign_pool), len(df_test) * 2)
        if sample_size > 0:
            benign_sample = benign_pool.sample(n=sample_size, random_state=42)
            df_test = pd.concat([df_test, benign_sample])
            # ลบตัวที่ถูกยืมไปเทสออกจาก Train
            df_train = df_train.drop(benign_sample.index)

    return df_train, df_test

def main():
    print("="*60)
    print("🌲 เริ่มต้นฝึกสอน Baseline Model (Random Forest - Aggregative)")
    print("="*60)
    
    df_train, df_test = prepare_baseline_data()
    
    if df_train.empty or df_test.empty:
        print("❌ ไม่พบข้อมูลเพียงพอสำหรับการทดสอบ")
        return
        
    # สมดุลข้อมูล Train (Undersampling)
    benign_train = df_train[df_train['Label'] == 0]
    malware_train = df_train[df_train['Label'] == 1]
    
    min_len = min(len(benign_train), len(malware_train))
    print(f"[*] ข้อมูล Train ก่อน Balance: Benign={len(benign_train)}, Malware={len(malware_train)}")
    
    if min_len == 0:
        print("❌ ขาดข้อมูล Class ใด Class หนึ่งใน Train set")
        return
        
    df_train_bal = pd.concat([
        benign_train.sample(n=min_len, random_state=42),
        malware_train.sample(n=min_len, random_state=42)
    ]).sample(frac=1, random_state=42) # Shuffle
    
    print(f"[*] นำข้อมูลไป Train ฝั่งละ: {min_len} โปรเซส")
    print(f"[*] นำข้อมูลไป Test (IceFire + Benign): {len(df_test)} โปรเซส")
    
    features = [c for c in df_train_bal.columns if c != 'Label']
    
    X_train = df_train_bal[features]
    y_train = df_train_bal['Label']
    X_test = df_test[features]
    y_test = df_test['Label']
    
    # สร้างและเทรนโมเดล Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # ทำนายผล
    y_pred = rf.predict(X_test)
    
    print("\n" + "="*60)
    print(f"📊 TRADITIONAL BASELINE REPORT (เป้าหมาย: {UNSEEN_MALWARE})")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=["Benign (0)", f"Unseen {UNSEEN_MALWARE} (1)"]))
    
    # แสดง Feature Importance (บอกว่า RF แอบดูอะไรในการตัดสินใจ)
    importances = pd.DataFrame({
        'Feature': features,
        'Importance (%)': rf.feature_importances_ * 100
    }).sort_values(by='Importance (%)', ascending=False)
    
    print("\n🔍 Feature Importance (RF อาศัยค่าสถิติไหนมากที่สุด?):")
    print(importances.to_string(index=False))
    
    print("\n💡 ข้อสังเกตสำหรับวิทยานิพนธ์:")
    print("ให้เปรียบเทียบค่า f1-score หรือ accuracy ของตารางนี้ กับตาราง uLSTM ของคุณ")
    print("หาก uLSTM ชนะ แสดงว่า 'การจดจำลำดับเวลา (Sequence)' สำคัญกว่า 'การดูแค่ค่าเฉลี่ย' ครับ!")

if __name__ == "__main__":
    main()