import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pyarrow.parquet as pq
import os

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
DATA_DIR = Path("./dataset_benign_balanced")

def check_dataset():
    print(f"🔍 กำลังค้นหาไฟล์ใน {DATA_DIR}...")
    files = list(DATA_DIR.rglob("*.parquet"))
    
    if not files:
        print("❌ ไม่พบไฟล์ .parquet เลย! กรุณาตรวจสอบชื่อโฟลเดอร์")
        return

    total_files = len(files)
    total_rows = 0
    total_size_bytes = 0
    process_counts = pd.Series(dtype=int)
    
    doc_flags = 0
    sys_flags = 0
    
    reference_schema = None
    schema_errors = 0
    corrupted_files = []

    print(f"🚀 กำลังตรวจสอบโครงสร้างไฟล์และสถิติ (Fast Metadata Scan)...")
    for f in tqdm(files, desc="Scanning Files"):
        try:
            # 1. เช็คขนาดไฟล์และจำนวนบรรทัดผ่าน PyArrow (เร็วกว่า Pandas 10 เท่า)
            total_size_bytes += os.path.getsize(f)
            parquet_file = pq.ParquetFile(f)
            total_rows += parquet_file.metadata.num_rows

            # 2. เช็ค Schema (โครงสร้างคอลัมน์ต้องเป๊ะทุกไฟล์)
            if reference_schema is None:
                reference_schema = parquet_file.schema
            elif parquet_file.schema != reference_schema:
                schema_errors += 1
                corrupted_files.append(f.name)

            # 3. โหลดแค่ 3 คอลัมน์เข้า RAM เพื่อเช็คผลลัพธ์ Feature Engineering & Downsampling
            df = pd.read_parquet(f, columns=['Process Name', 'Is_Document', 'Is_SystemFile'])
            process_counts = process_counts.add(df['Process Name'].value_counts(), fill_value=0)
            
            doc_flags += df['Is_Document'].sum()
            sys_flags += df['Is_SystemFile'].sum()
            
        except Exception as e:
            print(f"\n⚠️ Error reading {f.name}: {e}")
            corrupted_files.append(f.name)

    # จัดเรียงลำดับ Process ตามจำนวน Events
    process_counts = process_counts.sort_values(ascending=False)

    # ==========================================
    # 📊 พิมพ์รายงานสรุปผล
    # ==========================================
    print("\n" + "="*60)
    print("✅ BALANCED DATASET HEALTH CHECK REPORT (ความพร้อมก่อนเข้า AI)")
    print("="*60)
    print(f"📁 จำนวนไฟล์ทั้งหมด   : {total_files:,} ไฟล์")
    print(f"📝 จำนวนบรรทัด (Rows) : {total_rows:,} แถว")
    print(f"💾 ขนาดพื้นที่ดิสก์    : {total_size_bytes / (1024**3):.2f} GB")
    
    if schema_errors == 0:
        print(f"🧩 โครงสร้าง Schema   : สมบูรณ์ 100% (ทุกไฟล์โครงสร้างตรงกัน)")
    else:
        print(f"⚠️ โครงสร้าง Schema   : พบความผิดปกติ {schema_errors} ไฟล์!")
        
    print(f"📄 ฟีเจอร์ Is_Document: ดักจับไฟล์เอกสารได้ {int(doc_flags):,} เหตุการณ์")
    print(f"⚙️ ฟีเจอร์ Is_System  : ดักจับไฟล์ระบบได้ {int(sys_flags):,} เหตุการณ์")
    print("-" * 60)
    
    print("🔝 TOP 10 PROCESSES (เช็คสัดส่วน Downsampling):")
    for proc, count in process_counts.head(10).items():
        percentage = (count / total_rows) * 100
        print(f"   - {str(proc):<20} : {int(count):>12,} events ({percentage:>5.2f}%)")
    
    print("="*60)
    
    if corrupted_files:
        print("\n❌ พบไฟล์ที่มีปัญหา (กรุณาลบทิ้ง):")
        for bad_file in corrupted_files[:5]:
            print(f"   - {bad_file}")
        if len(corrupted_files) > 5:
            print(f"   ... และอื่นๆ อีก {len(corrupted_files) - 5} ไฟล์")

if __name__ == "__main__":
    check_dataset()