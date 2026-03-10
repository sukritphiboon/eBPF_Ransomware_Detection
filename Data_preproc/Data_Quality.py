import os
import glob
import json
import pandas as pd
from tqdm import tqdm

# --- CONFIGURATION ---
# ใส่โฟลเดอร์ทั้งหมดที่มีโอกาสเก็บข้อมูลไว้ เพื่อให้สแกนเจอรวดเดียว
SOURCE_DIRS = ["./dataset_clear_style", "./dataset_malware_collection"]
REPORT_FILE = "quality_audit_report_v4.csv"
TARGET_VICTIM_PATH = "/media/sukrit/512GB/Benign/data" 

def verify_datasets():
    print("="*65)
    print("🕵️‍♂️ เริ่มกระบวนการตรวจสอบคุณภาพ Dataset (Universal Audit V4)")
    print("="*65)

    run_folders = []
    # ค้นหาทั้ง RUN_ (Malware/Mixed) และ 512GB (Benign ล้วน)
    for d in SOURCE_DIRS:
        if os.path.exists(d):
            run_folders.extend(glob.glob(os.path.join(d, "RUN_*")))
            run_folders.extend(glob.glob(os.path.join(d, "512GB*")))

    if not run_folders:
        print("❌ ไม่พบโฟลเดอร์ข้อมูลในระบบ (ตรวจสอบพาธ SOURCE_DIRS)")
        return

    results = []

    for folder in tqdm(run_folders, desc="กำลังตรวจสอบ"):
        folder_name = os.path.basename(folder)
        
        # ค้นหาไฟล์แบบยืดหยุ่น (เพราะชื่อไฟล์ Benign มี Timestamp ต่อท้าย)
        parquet_files = glob.glob(os.path.join(folder, "recording*.parquet"))
        meta_files = glob.glob(os.path.join(folder, "*_metadata.json"))

        row = {
            "Folder_Name": folder_name,
            "Source_Directory": os.path.basename(os.path.dirname(folder)),
            "Run_Type": "Unknown",
            "Family": "Unknown",
            "Total_Events": 0,
            "Malware_Events": 0,
            "Benign_Events": 0,
            "Victim_Path_Hits": 0,
            "Verdict": "❌ FAIL",
            "Reason": ""
        }

        # 1. ตรวจสอบไฟล์พื้นฐาน
        if not parquet_files:
            row["Reason"] = "Missing recording parquet file"
            results.append(row)
            continue
            
        parquet_path = parquet_files[0]

        # 2. โหลด Metadata เพื่อระบุประเภทข้อมูล
        is_benign_only = False
        if meta_files:
            try:
                with open(meta_files[0], 'r') as f:
                    meta = json.load(f)
                    row["Run_Type"] = meta.get("Type", "Unknown")
                    # บางไฟล์ Benign อาจไม่มี key "Virus Family"
                    row["Family"] = meta.get("Virus Family", meta.get("Family", "Unknown"))
                    
                    if row["Family"].lower() in ["benign", "none", "normal", "unknown"]:
                        is_benign_only = True
            except: pass

        # ตรรกะสำคัญ: ถ้าชื่อโฟลเดอร์ขึ้นด้วย 512GB ถือเป็น Benign แน่นอน
        if folder_name.startswith("512GB") or "benign" in folder_name.lower():
            is_benign_only = True
            row["Family"] = "Benign_Only"

        # 3. โหลด Parquet มาวิเคราะห์เชิงลึก
        try:
            df = pd.read_parquet(parquet_path, columns=['Label', 'Path Name'])
            
            row["Total_Events"] = len(df)
            row["Malware_Events"] = (df['Label'] == 1).sum()
            row["Benign_Events"] = (df['Label'] == 0).sum()
            
            row["Victim_Path_Hits"] = df['Path Name'].str.contains(TARGET_VICTIM_PATH, na=False).sum()

            # -------------------------------------------------------------
            # 🧠 SMART VERDICT LOGIC (เกณฑ์การให้คะแนน)
            # -------------------------------------------------------------
            if row["Total_Events"] < 100:
                row["Verdict"] = "❌ FAIL"
                row["Reason"] = "Too few events (< 100)"
            
            elif is_benign_only:
                # กรณีเก็บข้อมูล Benign ล้วน (ไม่มี Malware)
                if row["Malware_Events"] > 0:
                    row["Verdict"] = "❌ FAIL"
                    row["Reason"] = "Found malware events (Label 1) in a Benign run!"
                elif row["Total_Events"] < 1000:
                    row["Verdict"] = "⚠️ LOW_SIGNAL"
                    row["Reason"] = "Benign simulator generated very little I/O"
                else:
                    row["Verdict"] = "✅ PASS"
                    row["Reason"] = "Excellent Benign Signal"
            
            else:
                # กรณี Malware หรือ Mixed Workload
                if row["Malware_Events"] == 0:
                    row["Verdict"] = "❌ FAIL"
                    row["Reason"] = "Malware crashed/failed to execute (0 Label 1)"
                elif row["Malware_Events"] < 500:
                    row["Verdict"] = "⚠️ LOW_SIGNAL"
                    row["Reason"] = "Malware ran but barely did any I/O (< 500)"
                elif row["Victim_Path_Hits"] < 100:
                    row["Verdict"] = "⚠️ LOW_SIGNAL"
                    row["Reason"] = "Malware didn't encrypt target directory"
                else:
                    row["Verdict"] = "✅ PASS"
                    row["Reason"] = "Strong Malware & Background Signal"

        except Exception as e:
            row["Verdict"] = "❌ FAIL"
            row["Reason"] = f"Corrupted Parquet: {str(e)[:50]}"

        results.append(row)

    # บันทึกรายงานเป็น CSV
    report_df = pd.DataFrame(results)
    report_df.to_csv(REPORT_FILE, index=False, encoding='utf-8-sig')
    
    # สรุปผล
    pass_count = (report_df['Verdict'] == '✅ PASS').sum()
    low_count = (report_df['Verdict'] == '⚠️ LOW_SIGNAL').sum()
    fail_count = (report_df['Verdict'] == '❌ FAIL').sum()

    print("\n" + "="*65)
    print(f"📊 สรุปผลการตรวจสอบ (ทั้งหมด {len(run_folders)} รอบ):")
    print(f"   ✅ ผ่านเกณฑ์ (PASS)       : {pass_count} รอบ")
    print(f"   ⚠️ สัญญาณอ่อน (LOW_SIGNAL) : {low_count} รอบ")
    print(f"   ❌ ล้มเหลว (FAIL)         : {fail_count} รอบ")
    print(f"\n📝 บันทึกรายงานรายละเอียดไว้ที่: {REPORT_FILE}")
    print("="*65)

if __name__ == "__main__":
    verify_datasets()