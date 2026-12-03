import pandas as pd
from pathlib import Path
from tqdm import tqdm
import gc
import random

# ==========================================
# ⚙️ CONFIGURATION (การตั้งค่า)
# ==========================================
RAW_DATA_DIR = Path("./dataset_clear_style") 
OUTPUT_DIR = Path("./dataset_benign_balanced") # เปลี่ยนจากไฟล์เดียว เป็นโฟลเดอร์ปลายทาง

DOWNSAMPLE_RATES = {
    "7z": 0.05,          
    "pip": 0.01,
    "tar": 0.20,         
    "shred": 0.20,       
    "dpkg-deb": 0.30     
}

DOC_EXTS = ['.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx', '.txt', '.csv', '.rtf']
SYS_EXTS = ['.so', '.so.6', '.sys', '.dll', '.bin', '.whl', '.sqlite', '.sqlite-wal', '.deb']

# ==========================================
# 🧠 CORE FUNCTIONS
# ==========================================
def extract_file_features(df):
    exts = df['Path Name'].str.extract(r'(\.[a-zA-Z0-9]+)$')[0].str.lower()
    df['Is_Document'] = exts.isin(DOC_EXTS).astype('int8')
    df['Is_SystemFile'] = exts.isin(SYS_EXTS).astype('int8')
    df['Is_Document'] = df['Is_Document'].fillna(0).astype('int8')
    df['Is_SystemFile'] = df['Is_SystemFile'].fillna(0).astype('int8')
    return df

def enforce_schema(df):
    type_mapping = {
        'Timestamp': 'float32',
        'OpCode': 'int32',
        'Offset (Bytes)': 'int64',
        'Size (Bytes)': 'int32',
        'Label': 'int32',
        'WaR': 'float32',
        'RaR': 'float32',
        'RaW': 'float32',
        'WaW': 'float32',
        'WaR Lapse': 'float32',
        'RaR Lapse': 'float32',
        'RaW Lapse': 'float32',
        'WaW Lapse': 'float32',
        'Process ID': 'int32',
        'Process Name': 'string',
        'Path Name': 'string',
        'Is_Document': 'int8',
        'Is_SystemFile': 'int8'
    }
    
    for col, dtype in type_mapping.items():
        if col in df.columns:
            if dtype == 'string':
                df[col] = df[col].astype(str)
            else:
                df[col] = df[col].fillna(0).astype(dtype)
                
    return df

def process_and_downsample(parquet_path):
    try:
        df = pd.read_parquet(parquet_path)
        if df.empty: return None

        proc_col = 'Process Name'
        if proc_col not in df.columns: return None
        df[proc_col] = df[proc_col].astype(str)
        
        dfs_to_keep = []
        
        for proc_name, keep_rate in DOWNSAMPLE_RATES.items():
            proc_pids = df[df[proc_col] == proc_name]['Process ID'].unique()
            if len(proc_pids) > 0:
                num_to_keep = max(1, int(len(proc_pids) * keep_rate))
                random.seed(42) # ล็อค Seed ให้ผลเหมือนเดิมทุกครั้ง
                pids_to_keep = random.sample(list(proc_pids), num_to_keep)
                survivor_df = df[(df[proc_col] == proc_name) & (df['Process ID'].isin(pids_to_keep))]
                dfs_to_keep.append(survivor_df)
                
        target_procs = list(DOWNSAMPLE_RATES.keys())
        other_df = df[~df[proc_col].isin(target_procs)]
        dfs_to_keep.append(other_df)
        
        processed_df = pd.concat(dfs_to_keep, ignore_index=True)
        processed_df = extract_file_features(processed_df)
        
        if 'Timestamp' in processed_df.columns:
            processed_df = processed_df.sort_values(by=['Timestamp']).reset_index(drop=True)
            
        return enforce_schema(processed_df)
        
    except Exception as e:
        print(f"\n⚠️ Error processing {parquet_path}: {e}")
        return None

# ==========================================
# 🚀 MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print(f"🔍 กำลังค้นหาไฟล์ recording*.parquet ใน {RAW_DATA_DIR}...")
    all_files = list(RAW_DATA_DIR.rglob("recording*.parquet"))
    print(f"📦 พบไฟล์ข้อมูลดิบทั้งหมด: {len(all_files)} ไฟล์")
    
    if len(all_files) == 0:
        print("❌ ไม่พบไฟล์ข้อมูล กรุณาตรวจสอบ RAW_DATA_DIR")
        exit()

    # สร้างโฟลเดอร์ปลายทาง
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_original_rows = 0
    total_processed_rows = 0
    saved_files_count = 0

    print(f"\n⏳ กำลังประมวลผลแบบ File-to-File (แยกไฟล์เพื่อป้องกัน PID ชนกัน)...")
    for file_path in tqdm(all_files, desc="Processing & Saving"):
        try:
            total_original_rows += pd.read_parquet(file_path, columns=['Process ID']).shape[0]
        except Exception: pass
        
        clean_df = process_and_downsample(file_path)
        
        if clean_df is not None and not clean_df.empty:
            total_processed_rows += len(clean_df)
            
            # ดึงชื่อโฟลเดอร์แม่ (เช่น 512GB15387) เพื่อเอามาตั้งเป็นชื่อไฟล์ให้ไม่ซ้ำกัน
            parent_folder = file_path.parent.name
            out_filename = f"balanced_{parent_folder}_{file_path.name}"
            out_filepath = OUTPUT_DIR / out_filename
            
            # เซฟลงโฟลเดอร์ใหม่เป็นรายไฟล์
            clean_df.to_parquet(out_filepath, index=False)
            saved_files_count += 1
            
        del clean_df
        gc.collect()

    print("\n" + "="*50)
    print("🎯 สรุปผลการปรับสมดุลข้อมูล (Data Balancing Report)")
    print("="*50)
    print(f"🔹 ข้อมูลดิบก่อนประมวลผล : {total_original_rows:,} แถว")
    print(f"🔹 ข้อมูลหลังประมวลผล    : {total_processed_rows:,} แถว")
    if total_original_rows > 0:
        print(f"📉 อัตราการลดขนาดรวม     : {((total_original_rows - total_processed_rows) / total_original_rows * 100):.2f}%")
    print(f"💾 สร้างไฟล์สำเร็จทั้งหมด  : {saved_files_count} ไฟล์ (พร้อมโยนเข้าโฟลเดอร์ dataset_final_for_ai)")
    print("="*50)