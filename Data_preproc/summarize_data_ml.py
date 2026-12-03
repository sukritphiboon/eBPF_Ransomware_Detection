import os
import glob
import pandas as pd
from tqdm import tqdm
from collections import Counter

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
DATASET_DIR = "./dataset_final_for_ai"

def summarize_ml_dataset():
    print(f"📊 กำลังรวบรวมสถิติ Dataset สำหรับ AI ใน {DATASET_DIR}...")
    
    all_files = glob.glob(os.path.join(DATASET_DIR, "**", "recording*.parquet"), recursive=True)
    
    if not all_files:
        print("❌ ไม่พบไฟล์ข้อมูล .parquet")
        return

    stats = {
        "total_files": len(all_files),
        "malware_families": Counter(),
        "total_rows": 0,
        "label_counts": Counter(),
        "process_counts": Counter(),
        "file_sizes_gb": 0
    }

    for f in tqdm(all_files, desc="Analyzing Files"):
        try:
            # ตรวจสอบว่าเป็น Malware หรือ Benign จาก Path
            is_malware = "Benign" not in f
            
            # อ่านข้อมูลพื้นฐาน
            df = pd.read_parquet(f, columns=['Label', 'Process Name'])
            
            stats["total_rows"] += len(df)
            stats["label_counts"].update(df['Label'].tolist())
            stats["process_counts"].update(df['Process Name'].dropna().unique().tolist())
            stats["file_sizes_gb"] += os.path.getsize(f) / (1024**3)

            if is_malware:
                # พยายามดึงชื่อตระกูลมัลแวร์จากชื่อโฟลเดอร์ (เช่น RUN_LockBit_...)
                folder_name = os.path.basename(os.path.dirname(f))
                family = folder_name.split('_')[1] if '_' in folder_name else "Unknown"
                stats["malware_families"][family] += 1
            else:
                stats["malware_families"]["Benign (Clean)"] += 1
                
        except Exception as e:
            print(f"[WARN] Skipping {f}: {e}")