import os
import glob
import json
import pandas as pd
from tqdm import tqdm

# --- CONFIGURATION ---
# ใส่โฟลเดอร์ทั้งหมดที่มีโอกาสเก็บข้อมูลไว้ เพื่อให้สแกนเจอรวดเดียว
SOURCE_DIRS = ["./dataset_benign_balanced", "./dataset_malware_collection"]
REPORT_FILE = "quality_audit_report_v4.csv"
TARGET_VICTIM_PATH = "/media" 

def verify_datasets():
    print("="*65)
    print("[AUDIT] เริ่มกระบวนการตรวจสอบคุณภาพ Dataset (Universal Audit V4)")
    print("="*65)

    target_files = []
    # ค้นหาไฟล์ Parquet ทั้งหมดที่เกี่ยวข้อง
    for d in SOURCE_DIRS:
        if os.path.exists(d):
            # ค้นหาแบบ Folder-based สำหรับข้อมูลดิบ (RUN_*, 512GB*)
            target_files.extend(glob.glob(os.path.join(d, "RUN_*", "recording*.parquet")))
            target_files.extend(glob.glob(os.path.join(d, "512GB*", "recording*.parquet")))
            # ค้นหาแบบ File-based สำหรับไฟล์ที่ผ่านการ Balanced แล้ว
            target_files.extend(glob.glob(os.path.join(d, "balanced_*.parquet")))

    if not target_files:
        print("[FAIL] ไม่พบไฟล์ .parquet ข้อมูลในระบบ (ตรวจสอบพาธ SOURCE_DIRS)")
        return

    results = []

    for parquet_path in tqdm(target_files, desc="กำลังตรวจสอบ"):
        folder_path = os.path.dirname(parquet_path)
        folder_name = os.path.basename(folder_path)
        file_name = os.path.basename(parquet_path)
        
        meta_files = glob.glob(os.path.join(folder_path, "*_metadata.json"))

        row = {
            "Folder_Name": file_name if file_name.startswith("balanced_") else folder_name,
            "Source_Directory": os.path.basename(folder_path),
            "Run_Type": "Unknown",
            "Family": "Unknown",
            "Total_Events": 0,
            "Malware_Events": 0,
            "Benign_Events": 0,
            "Victim_Path_Hits": 0,
            "Verdict": "[FAIL] FAIL",
            "Reason": ""
        }

        # โหลด Metadata เพื่อระบุประเภทข้อมูล (เฉพาะข้อมูลดิบที่มีไฟล์ json)
        is_benign_only = False
        if meta_files and not file_name.startswith("balanced_"):
            try:
                with open(meta_files[0], 'r') as f:
                    meta = json.load(f)
                    row["Run_Type"] = meta.get("Type", "Unknown")
                    # บางไฟล์ Benign อาจไม่มี key "Virus Family"
                    row["Family"] = meta.get("Virus Family", meta.get("Family", "Unknown"))
                    
                    if row["Family"].lower() in ["benign", "none", "normal", "unknown"]:
                        is_benign_only = True
            except Exception: pass

        # ตรรกะสำคัญ: กำหนดความเป็น Benign
        if folder_name.startswith("512GB") or "benign" in folder_name.lower() or file_name.startswith("balanced_"):
            is_benign_only = True
            row["Family"] = "Benign_Only"
            if file_name.startswith("balanced_"):
                row["Run_Type"] = "Balanced_Benign"

        # 3. โหลด Parquet มาวิเคราะห์เชิงลึก
        try:
            df = pd.read_parquet(parquet_path, columns=['Label', 'Path Name'])
            
            row["Total_Events"] = len(df)
            row["Malware_Events"] = (df['Label'] == 1).sum()
            row["Benign_Events"] = (df['Label'] == 0).sum()
            
            row["Victim_Path_Hits"] = df['Path Name'].str.contains(TARGET_VICTIM_PATH, na=False).sum()

            # -------------------------------------------------------------
            # [LOGIC] SMART VERDICT LOGIC (เกณฑ์การให้คะแนน)
            # -------------------------------------------------------------
            if row["Total_Events"] < 100:
                row["Verdict"] = "[FAIL] FAIL"
                row["Reason"] = "Too few events (< 100)"
            
            elif is_benign_only:
                # กรณีเก็บข้อมูล Benign ล้วน (ไม่มี Malware)
                if row["Malware_Events"] > 0:
                    row["Verdict"] = "[FAIL] FAIL"
                    row["Reason"] = "Found malware events (Label 1) in a Benign run!"
                elif row["Total_Events"] < 1000:
                    row["Verdict"] = "[WARN] LOW_SIGNAL"
                    row["Reason"] = "Benign simulator generated very little I/O"
                else:
                    row["Verdict"] = "[PASS] PASS"
                    row["Reason"] = "Excellent Benign Signal"
            
            else:
                # กรณี Malware หรือ Mixed Workload
                if row["Malware_Events"] == 0:
                    row["Verdict"] = "[FAIL] FAIL"
                    row["Reason"] = "Malware crashed/failed to execute (0 Label 1)"
                elif row["Malware_Events"] < 500:
                    row["Verdict"] = "[WARN] LOW_SIGNAL"
                    row["Reason"] = "Malware ran but barely did any I/O (< 500)"
                elif row["Victim_Path_Hits"] < 100:
                    row["Verdict"] = "[WARN] LOW_SIGNAL"
                    row["Reason"] = "Malware didn't encrypt target directory"
                else:
                    row["Verdict"] = "[PASS] PASS"
                    row["Reason"] = "Strong Malware & Background Signal"

        except Exception as e:
            row["Verdict"] = "[FAIL] FAIL"
            row["Reason"] = f"Corrupted Parquet: {str(e)[:50]}"

        results.append(row)

    # บันทึกรายงานเป็น CSV
    report_df = pd.DataFrame(results)
    report_df.to_csv(REPORT_FILE, index=False, encoding='utf-8-sig')
    
    # สรุปผล
    pass_count = (report_df['Verdict'] == '[PASS] PASS').sum()
    low_count = (report_df['Verdict'] == '[WARN] LOW_SIGNAL').sum()
    fail_count = (report_df['Verdict'] == '[FAIL] FAIL').sum()

    print("\n" + "="*65)
    print(f"[SUMMARY] สรุปผลการตรวจสอบ (ทั้งหมด {len(target_files)} รอบ/ไฟล์):")
    print(f"   [PASS] ผ่านเกณฑ์ (PASS)       : {pass_count} รอบ")
    print(f"   [WARN] สัญญาณอ่อน (LOW_SIGNAL) : {low_count} รอบ")
    print(f"   [FAIL] ล้มเหลว (FAIL)         : {fail_count} รอบ")
    print(f"\n[SAVE] บันทึกรายงานรายละเอียดไว้ที่: {REPORT_FILE}")
    print("="*65)

if __name__ == "__main__":
    verify_datasets()