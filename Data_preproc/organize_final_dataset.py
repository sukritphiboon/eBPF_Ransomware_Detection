import os
import shutil
import pandas as pd
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
REPORT_FILE = "quality_audit_report_v4.csv"
DEST_DIR = "./dataset_final_for_ai"

def organize_golden_dataset():
    if not os.path.exists(REPORT_FILE):
        print(f"[ERR] ไม่พบไฟล์รายงาน {REPORT_FILE}. กรุณารัน dataset_quality_verifier.py ก่อนครับ")
        return

    print("="*65)
    print("[PKG] เริ่มต้นคัดแยก Golden Dataset สำหรับฝึกสอน AI")
    print("="*65)

    try:
        df_report = pd.read_csv(REPORT_FILE)
    except Exception as e:
        print(f"[ERR] ไม่สามารถอ่านไฟล์ CSV ได้: {e}")
        return

    # กรองเอาเฉพาะที่ผ่านเกณฑ์
    passed_runs = df_report[df_report['Verdict'] == '[PASS] PASS'].copy()
    
    if len(passed_runs) == 0:
        print("[WARN] ไม่มีข้อมูลใดผ่านเกณฑ์เลย! กรุณาตรวจสอบไฟล์รายงาน")
        return

    # ทำความสะอาดชื่อ Family ป้องกันโฟลเดอร์ซ้ำซ้อนจากตัวพิมพ์เล็ก/ใหญ่ (เช่น akira -> Akira)
    passed_runs['Family'] = passed_runs['Family'].astype(str).str.strip().str.title()
    
    # เปลี่ยนชื่อ Family ที่เป็นคนดี (ถ้ามีใน Report) ให้ไปอยู่โฟลเดอร์ Benign_Only
    passed_runs.loc[passed_runs['Family'].str.lower().isin(['benign', 'normal', 'clear', 'nan', 'none']), 'Family'] = 'Benign_Only'

    os.makedirs(DEST_DIR, exist_ok=True)
    print(f"[*] พบข้อมูลคุณภาพสูง (PASS) จำนวน {len(passed_runs)} รอบ กำลังดำเนินการคัดลอก...")

    success_count = 0
    family_summary = {} # เก็บสถิติแยกตามตระกูล
    missing_folders = []
    
    for _, row in tqdm(passed_runs.iterrows(), total=len(passed_runs), desc="Copying files"):
        folder_name = str(row['Folder_Name']).strip()
        family_name = str(row['Family']).strip()
        source_base = str(row['Source_Directory']).strip()
        
        # ประกอบพาธต้นทางและปลายทาง
        src_path = os.path.join(".", source_base, folder_name)
        dest_family_path = os.path.join(DEST_DIR, family_name, folder_name)
        
        if not os.path.exists(src_path):
            missing_folders.append(src_path)
            continue

        os.makedirs(dest_family_path, exist_ok=True)
        
        # ก๊อปปี้ไฟล์ทุกนามสกุลที่เกี่ยวข้องแบบไดนามิก
        files_to_copy = glob.glob(os.path.join(src_path, "*.parquet")) + \
                        glob.glob(os.path.join(src_path, "*.json")) + \
                        glob.glob(os.path.join(src_path, "*.jsonl"))
        
        copied_any = False
        for f_path in files_to_copy:
            dest_file = os.path.join(dest_family_path, os.path.basename(f_path))
            try:
                shutil.copy2(f_path, dest_file)
                copied_any = True
            except Exception as e: 
                pass
                
        if copied_any:
            success_count += 1
            # นับยอดแยกตามตระกูล
            family_summary[family_name] = family_summary.get(family_name, 0) + 1

    # --- สรุปผลการทำงาน ---
    print("\n" + "="*65)
    print(f"[OK] คัดแยกข้อมูลเสร็จสมบูรณ์! (สำเร็จ {success_count}/{len(passed_runs)} โฟลเดอร์)")
    print("="*65)
    
    print("[STAT] สรุปจำนวนข้อมูลที่พร้อมเทรน AI (แยกตามตระกูล):")
    for fam, count in sorted(family_summary.items(), key=lambda x: x[1], reverse=True):
        print(f"   [FAM] {fam:<15}: {count:>5} รอบ")
        
    print("\n[DIR] จัดเก็บไว้ที่:", os.path.abspath(DEST_DIR))
    print("="*65)

    # แจ้งเตือนถ้ามีโฟลเดอร์ไหนหาไม่เจอ (มีใน Report แต่ไฟล์จริงหายไป)
    if missing_folders:
        print(f"\n[WARN] คำเตือน: หาโฟลเดอร์ต้นทางไม่พบจำนวน {len(missing_folders)} รายการ (อาจถูกลบไปแล้ว):")
        for mf in missing_folders[:5]:
            print(f"   - {mf}")
        if len(missing_folders) > 5:
            print(f"   ... และอื่นๆ อีก {len(missing_folders) - 5} รายการ")

if __name__ == "__main__":
    organize_golden_dataset()