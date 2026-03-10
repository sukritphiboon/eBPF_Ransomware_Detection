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
        print(f"❌ ไม่พบไฟล์รายงาน {REPORT_FILE}. กรุณารัน dataset_quality_verifier.py ก่อนครับ")
        return

    print("="*65)
    print("📦 เริ่มต้นคัดแยก Golden Dataset สำหรับฝึกสอน AI")
    print("="*65)

    df_report = pd.read_csv(REPORT_FILE)
    passed_runs = df_report[df_report['Verdict'] == '✅ PASS']
    
    if len(passed_runs) == 0:
        print("⚠️ ไม่มีข้อมูลใดผ่านเกณฑ์เลย! กรุณาตรวจสอบไฟล์รายงาน")
        return

    os.makedirs(DEST_DIR, exist_ok=True)
    print(f"[*] พบข้อมูลคุณภาพสูง (PASS) จำนวน {len(passed_runs)} รอบ กำลังดำเนินการคัดลอก...")

    success_count = 0
    
    for _, row in tqdm(passed_runs.iterrows(), total=len(passed_runs), desc="Copying files"):
        folder_name = row['Folder_Name']
        family_name = row['Family']
        source_base = row['Source_Directory']
        
        # ประกอบพาธต้นทาง
        src_path = os.path.join(".", source_base, folder_name)
        dest_family_path = os.path.join(DEST_DIR, family_name, folder_name)
        
        if not os.path.exists(src_path):
            continue

        os.makedirs(dest_family_path, exist_ok=True)
        
        # ก๊อปปี้ไฟล์ทุกนามสกุลที่เกี่ยวข้องแบบไดนามิก (ไม่สนใจว่าชื่อจะยาวแค่ไหน)
        files_to_copy = glob.glob(os.path.join(src_path, "*.parquet")) + \
                        glob.glob(os.path.join(src_path, "*.json")) + \
                        glob.glob(os.path.join(src_path, "*.jsonl"))
        
        copied_any = False
        for f_path in files_to_copy:
            dest_file = os.path.join(dest_family_path, os.path.basename(f_path))
            try:
                shutil.copy2(f_path, dest_file)
                copied_any = True
            except: pass
                
        if copied_any:
            success_count += 1

    print("\n" + "="*65)
    print(f"✅ คัดแยกข้อมูลเสร็จสมบูรณ์!")
    print(f"   - คัดลอกสำเร็จ: {success_count} โฟลเดอร์")
    print(f"   - จัดเก็บแยกตามตระกูลไว้ที่: {os.path.abspath(DEST_DIR)}")
    print("="*65)

if __name__ == "__main__":
    organize_golden_dataset()