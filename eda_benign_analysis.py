import os
import glob
import pandas as pd
import numpy as np
import json
import multiprocessing
from collections import Counter
from tqdm import tqdm
import gc

# --- Configuration ---
<<<<<<< HEAD
<<<<<<< HEAD
BENIGN_DIR = "./dataset_benign_balanced"  # โฟลเดอร์ที่เก็บไฟล์ Benign Parquet
=======
BENIGN_DIR = "./dataset_clear_style"
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
=======
BENIGN_DIR = "./dataset_clear_style"
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b

def analyze_benign_worker(file):
    """Worker function สำหรับวิเคราะห์ EDA รายไฟล์"""
    try:
        # อ่านเฉพาะคอลัมน์ที่จำเป็นเพื่อประหยัด RAM
        cols = ['Timestamp', 'Process Name', 'OpCode', 'Size (Bytes)', 'Path Name', 'Label']
        df = pd.read_parquet(file, columns=cols)
        
        # กรองเอาเฉพาะ Benign (Label 0) เผื่อมีข้อมูลปน
        df = df[df['Label'] == 0].copy()
        if df.empty:
            return None

        duration = df['Timestamp'].max() - df['Timestamp'].min()
        total_bytes = df['Size (Bytes)'].sum()
        
        # สถิติราย Process (Top I/O)
        proc_io = df.groupby('Process Name')['Size (Bytes)'].sum().to_dict()
        
        # สถิติราย Path (Popular Files)
        path_hits = df['Path Name'].value_counts().head(20).to_dict()
        
        # แยก Read/Write
        rw_split = df.groupby('OpCode')['Size (Bytes)'].sum().to_dict()
        
        # หาความถี่ของ Event ต่อวินาที
        event_density = len(df) / duration if duration > 0 else 0

        return {
            "success": True,
            "events": len(df),
            "total_bytes": total_bytes,
            "duration": duration,
            "proc_io": proc_io,
            "path_hits": path_hits,
            "rw_split": rw_split,
            "event_density": event_density,
            "avg_io_size": df['Size (Bytes)'].mean()
        }
    except Exception as e:
        return {"success": False, "error": str(e), "file": file}

def run_benign_eda():
    print(f"🔍 Starting Benign EDA on: {BENIGN_DIR}")
    
    # ค้นหาไฟล์ (รองรับทั้งโครงสร้าง RUN_ และ 512GB_)
<<<<<<< HEAD
<<<<<<< HEAD
    files = glob.glob(os.path.join(BENIGN_DIR, "**", "balanced_*.parquet"), recursive=True)
=======
    files = glob.glob(os.path.join(BENIGN_DIR, "**", "recording*.parquet"), recursive=True)
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
=======
    files = glob.glob(os.path.join(BENIGN_DIR, "**", "recording*.parquet"), recursive=True)
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
    
    if not files:
        print("❌ No benign parquet files found.")
        return

<<<<<<< HEAD
<<<<<<< HEAD
    num_workers = min(16, multiprocessing.cpu_count() // 2)
=======
    num_workers = min(4, multiprocessing.cpu_count() // 2)
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
=======
    num_workers = min(4, multiprocessing.cpu_count() // 2)
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
    print(f"📦 Found {len(files)} files. Processing with {num_workers} workers...")

    # ใช้ Multiprocessing แบบจำกัดงานต่อลูกข่ายเพื่อความปลอดภัยของ RAM
    with multiprocessing.Pool(processes=num_workers, maxtasksperchild=1) as pool:
        results = list(tqdm(pool.imap_unordered(analyze_benign_worker, files), total=len(files), desc="📊 Analyzing"))

    # --- Aggregation ---
    global_proc_io = Counter()
    global_path_hits = Counter()
    global_rw_bytes = Counter()
    total_events = 0
    total_bytes = 0
    total_duration = 0
    densities = []
    io_sizes = []

    for res in results:
        if res and res.get("success"):
            total_events += res["events"]
            total_bytes += res["total_bytes"]
            total_duration += res["duration"]
            global_proc_io.update(res["proc_io"])
            global_path_hits.update(res["path_hits"])
            global_rw_bytes.update(res["rw_split"])
            densities.append(res["event_density"])
            io_sizes.append(res["avg_io_size"])

    if total_events == 0:
        print("❌ No valid data collected.")
        return

    # --- Report Output ---
    print("\n" + "="*70)
    print(f"📈 BENIGN BEHAVIORAL REPORT (Baseline Analysis)")
    print("="*70)
    print(f"🔹 Total Observed Events : {total_events:,}")
    print(f"🔹 Total Data Processed  : {total_bytes / (1024**3):.2f} GB")
    print(f"🔹 Avg I/O Density       : {np.mean(densities):.2f} events/sec")
    print(f"🔹 Avg I/O Operation Size: {np.mean(io_sizes) / 1024:.2f} KB")
    
    # Read (2) vs Write (1)
    write_b = global_rw_bytes.get(1, 0) + global_rw_bytes.get(3, 0) # รวม WRITE/OPEN_W
    read_b = global_rw_bytes.get(2, 0)
    print(f"🔹 Workload Balance      : Read {read_b/total_bytes*100:2.1f}% | Write {write_b/total_bytes*100:2.1f}%")

    print("\n🔝 TOP 10 PROCESSES BY I/O VOLUME:")
    print(f"{'Process Name':<25} | {'Data Volume (MB)':>18}")
    print("-" * 46)
    for proc, val in global_proc_io.most_common(10):
        print(f"{proc[:25]:<25} | {val / (1024**2):>18,.2f} MB")

    print("\n📂 TOP 10 ACCESSED PATHS (HIT COUNTS):")
    print(f"{'File Path':<45} | {'Access Count':>12}")
    print("-" * 60)
    for path, count in global_path_hits.most_common(10):
        # ตัดชื่อ Path ให้สั้นลงเพื่อความสวยงาม
        display_path = "..." + path[-42:] if len(path) > 45 else path
        print(f"{display_path:<45} | {count:>12,}")

    print("\n💡 Insights for ML Feature Engineering:")
    # วิเคราะห์ว่า Benign มักทำอะไร
    top_proc = global_proc_io.most_common(1)[0][0]
    print(f"   - [Baseline] ข้อมูลปกติถูกครอบงำโดยโปรเซส: '{top_proc}'")
    print(f"   - [Entropy Hint] หากในอนาคตมีโปรเซสอื่นทำ Write ทะลุ {np.mean(densities)*2:.1f} ev/s อาจเป็นพฤติกรรมผิดปกติ")
    print("="*70)

if __name__ == "__main__":
    # ป้องกันปัญหา Multiprocessing บน Windows
    multiprocessing.freeze_support()
    run_benign_eda()