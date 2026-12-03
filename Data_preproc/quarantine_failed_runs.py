import os
import shutil
import glob
import json
import pandas as pd
from tqdm import tqdm

# =========================================================================
# --- CONFIGURATION (การตั้งค่า) ---
# =========================================================================
# โฟลเดอร์ที่เก็บข้อมูลดิบ (ปรับให้ตรงกับที่คุณใช้)
SOURCE_DIRS = ["./dataset_malware_collection"]

# โฟลเดอร์ปลายทางสำหรับย้ายข้อมูลที่เสีย (Quarantine)
QUARANTINE_DIR = "./dataset_quarantine"

# [สำคัญ] ตั้งเป็น True เพื่อทำการย้ายไฟล์จริง, False เพื่อแค่แสดงรายงาน (Dry Run)
MOVE_FILES = True 

def scan_and_quarantine():
    print("="*65)
    print("🕵️‍♂️ ตรวจสอบและคัดแยกข้อมูลที่รัน Ransomware ไม่ขึ้น (No Malware Events)")
    print("="*65)

    if MOVE_FILES:
        os.makedirs(QUARANTINE_DIR, exist_ok=True)

    run_folders = []
    for d in SOURCE_DIRS:
        if os.path.exists(d):
            # หาเฉพาะโฟลเดอร์ที่ขึ้นต้นด้วย RUN_ (ซึ่งปกติคือ Malware/Mixed)
            # ไม่เอา 512GB... หรือโฟลเดอร์อื่นๆ ที่ไม่ใช่ผลการรัน
            run_folders.extend(glob.glob(os.path.join(d, "RUN_*")))

    failed_runs = []

    for folder in tqdm(run_folders, desc="Scanning Datasets"):
        folder_name = os.path.basename(folder)
        parquet_path = os.path.join(folder, "recording.parquet")
        meta_path = os.path.join(folder, "recording_metadata.json")

        # 1. ถ้าไม่มีไฟล์ Parquet ถือว่าเสีย (Incomplete Run)
        if not os.path.exists(parquet_path):
            failed_runs.append((folder, "Missing Parquet File"))
            continue

        # 2. ตรวจสอบว่าเป็น Benign Run หรือไม่ (ถ้าใช่ เราจะไม่คาดหวัง Malware Events)
        is_benign_run = False
        
        # เช็คจากชื่อโฟลเดอร์ (ถ้ามีคำว่า BENIGN แต่ไม่มี MIXED)
        if "BENIGN" in folder_name.upper() and "MIXED" not in folder_name.upper():
             is_benign_run = True
        
        # เช็คจาก Metadata เพื่อความชัวร์
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                    # เช็ค Type หรือ Family
                    if meta.get("Type") == "Benign Only" or \
                       str(meta.get("Virus Family")).lower() in ["benign", "none"]:
                        is_benign_run = True
            except Exception: pass
        
        # ถ้าเป็น Benign Run ให้ข้ามไป (เพราะมันไม่มี Malware Events อยู่แล้ว)
        if is_benign_run:
            continue

        # 3. โหลด Parquet เช็คจำนวน Label 1 (Malware Events)
        try:
            # อ่านเฉพาะคอลัมน์ Label เพื่อความเร็ว
            df = pd.read_parquet(parquet_path, columns=['Label'])
            malware_count = (df['Label'] == 1).sum()
            
            if malware_count == 0:
                failed_runs.append((folder, "Zero Malware Events (Label 1 = 0)"))
            elif malware_count < 100: # เกณฑ์ขั้นต่ำ (อาจเป็น Noise หรือรันไม่สมบูรณ์)
                failed_runs.append((folder, f"Low Malware Events ({malware_count} events)"))
                
        except Exception as e:
            failed_runs.append((folder, f"Corrupted Parquet File: {e}"))

    print("\n" + "="*65)
    print(f"📊 สรุปผลการตรวจสอบ:")
    print(f"   - ตรวจสอบทั้งหมด : {len(run_folders)} โฟลเดอร์")
    print(f"   - พบปัญหา (Failed): {len(failed_runs)} โฟลเดอร์")
    print("="*65)

    if failed_runs:
        print("\nรายชื่อโฟลเดอร์ที่มีปัญหา:")
        for path, reason in failed_runs:
            print(f"   ❌ [{reason}] {os.path.basename(path)}")
            
            if MOVE_FILES:
                dest = os.path.join(QUARANTINE_DIR, os.path.basename(path))
                try:
                    # ถ้ามีโฟลเดอร์ชื่อซ้ำใน Quarantine ให้ลบของเก่าทิ้งก่อน (หรือเปลี่ยนชื่อ)
                    if os.path.exists(dest):
                        shutil.rmtree(dest)
                    
                    shutil.move(path, dest)
                    print(f"      -> Moved to {QUARANTINE_DIR}")
                except Exception as e:
                    print(f"      -> Move Failed: {e}")
        
        if not MOVE_FILES:
            print(f"\n💡 คำแนะนำ: ตั้งค่าตัวแปร MOVE_FILES = True ในบรรทัดที่ 18 เพื่อย้ายไฟล์เหล่านี้ไปที่ {QUARANTINE_DIR}")
    else:
        print("✅ เยี่ยมมาก! ไม่พบข้อมูลที่มีปัญหา ทุกรอบมี Malware Events ครบถ้วน")

if __name__ == "__main__":
    scan_and_quarantine()
