import os
import glob
import pandas as pd
from tqdm import tqdm

# โฟลเดอร์ที่เก็บข้อมูล Benign แบบเก่า
SOURCE_DIRS = ["./dataset_clear_style", "./dataset_final_for_ai/Benign_Only"]
PREFIX_TO_ADD = "/media/sukrit/512GB/Benign/data/"

def fix_benign_paths():
    print("="*60)
    print("🔧 เริ่มต้นกระบวนการซ่อมแซมข้อมูล Benign (Data Imputation)")
    print("="*60)

    parquet_files = []
    for d in SOURCE_DIRS:
        if os.path.exists(d):
            parquet_files.extend(glob.glob(os.path.join(d, "**", "recording*.parquet"), recursive=True))

    if not parquet_files:
        print("❌ ไม่พบไฟล์ Parquet ที่ต้องแก้ไข")
        return

    fixed_count = 0
    already_good_count = 0

    for file_path in tqdm(parquet_files, desc="กำลังตรวจสอบและแก้ไข"):
        try:
            df = pd.read_parquet(file_path)
            if df.empty or 'Path Name' not in df.columns:
                continue

            # ตรวจสอบว่าไฟล์นี้เป็น Path สั้นๆ (ไม่มีเครื่องหมาย / นำหน้า) หรือไม่
            sample_paths = df['Path Name'].dropna().astype(str).head(100)
            needs_fixing = any(not p.startswith('/') for p in sample_paths if p.strip() != '')

            if needs_fixing:
                # ทำการเติม Prefix เข้าไปข้างหน้าชื่อไฟล์เดิม
                df['Path Name'] = df['Path Name'].apply(
                    lambda x: PREFIX_TO_ADD + str(x) if pd.notna(x) and str(x).strip() != '' and not str(x).startswith('/') else x
                )
                
                # เซฟทับไฟล์เดิมเลย
                df.to_parquet(file_path, index=False)
                fixed_count += 1
            else:
                already_good_count += 1

        except Exception as e:
            print(f"\n[!] Error file {os.path.basename(file_path)}: {e}")

    print("\n" + "="*60)
    print(f"✅ สรุปการซ่อมแซมข้อมูล:")
    print(f"   - ซ่อมแซมและเติม Full Path สำเร็จ: {fixed_count} ไฟล์")
    print(f"   - ไฟล์ที่สมบูรณ์อยู่แล้ว (ไม่ต้องแก้): {already_good_count} ไฟล์")
    print("="*60)
    print("💡 ตอนนี้ข้อมูล Benign และ Malware ของคุณมีโครงสร้าง Path ที่ยุติธรรมแล้วครับ!")

if __name__ == "__main__":
    fix_benign_paths()