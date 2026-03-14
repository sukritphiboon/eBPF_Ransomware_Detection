import os
import glob
import pandas as pd
from collections import Counter
import json
import gc
import argparse
import multiprocessing
from tqdm import tqdm

# กำหนดโฟลเดอร์หลักที่เก็บข้อมูล Dataset
DATA_DIR = "./dataset_malware_collection"

def process_single_file(file):
    """ฟังก์ชันสำหรับประมวลผลไฟล์เดียว (Worker Function สำหรับ Multiprocessing)"""
    try:
        folder_path = os.path.dirname(file)
        file_size = os.path.getsize(file)
        
        # อ่าน Metadata
        meta_file = os.path.join(folder_path, "recording_metadata.json")
        family = "Unknown/Benign"
        workload_type = "Unknown"
        if os.path.exists(meta_file):
            with open(meta_file, 'r', encoding='utf-8') as f_meta:
                meta_data = json.load(f_meta)
                family = meta_data.get("Virus Family", "Benign")
                workload_type = meta_data.get("Type", "Unknown")
        
        # ควบรวมประเภท RW
        if workload_type == "RW":
            workload_type = "Ransomware Only"
        
        df = pd.read_parquet(file)
        current_len = len(df)
        num_cols = len(df.columns)
        
        # สกัดสถิติ
        l_counts = df['Label'].value_counts().to_dict()
        o_counts = df['OpCode'].value_counts().to_dict()
        m_counts = df.isnull().sum().to_dict()
        malware_events = int((df['Label'] == 1).sum())

        del df
        gc.collect()

        return {
            "success": True,
<<<<<<< HEAD
            "file": file,
=======
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
            "file_size": file_size,
            "total_events": current_len,
            "num_columns": num_cols,
            "label_counts": l_counts,
            "opcode_counts": o_counts,
            "missing_counts": m_counts,
            "family": family,
            "workload_type": workload_type,
            "malware_events": malware_events
        }
    except Exception as e:
        return {"success": False, "error": str(e), "file": file}

def update_nested_stats(target_dict, key, runs, total, malware):
    """Helper สำหรับการสะสมค่าใน Dictionary ซ้อนกัน"""
    if key not in target_dict:
        target_dict[key] = {'runs': 0, 'total_events': 0, 'malware_events': 0}
    target_dict[key]['runs'] += runs
    target_dict[key]['total_events'] += total
    target_dict[key]['malware_events'] += malware

def summarize_data(save_csv=False):
    print(f"🔍 เริ่มต้นสแกนหาไฟล์ข้อมูลใน: {DATA_DIR}\n")
    
    # ค้นหาไฟล์ recording.parquet ในทุกๆ โฟลเดอร์ที่รันจบแล้ว
    search_pattern = os.path.join(DATA_DIR, "RUN_*", "recording.parquet")
    parquet_files = glob.glob(search_pattern)
    
    if not parquet_files:
        print("❌ ไม่พบไฟล์ recording.parquet ในโฟลเดอร์ที่ระบุ")
        print("   (โปรดตรวจสอบว่าระบบรันเสร็จสมบูรณ์และมีการสร้างไฟล์ Parquet ไว้แล้ว)")
        return

    # [FIX] ป้องกันเครื่องค้าง: จำกัดจำนวน Worker ตามขนาด RAM
    # แนะนำ: 1 Core ต่อ RAM 4GB (เช่น RAM 16GB ให้ใช้สูงสุด 4 cores)
    # หากเครื่องยังค้าง ให้ปรับเลข 4 ใน min(4, ...) ลงเหลือ 2
    cpu_count = multiprocessing.cpu_count()
    num_workers = min(5, max(1, cpu_count // 2))
    print(f"📂 พบไฟล์ {len(parquet_files)} ไฟล์ | ใช้ CPU {num_workers} cores (Safe Mode)...\n")
    
    total_events = 0
    total_file_size = 0
    num_columns = 0
    label_counts = Counter()
    opcode_counts = Counter()
    missing_counts = Counter()
    type_stats = {}    # { 'TypeName': {'runs': 0, 'total_events': 0, 'malware_events': 0} }
    family_stats = {}  # { 'FamilyName': {'runs': 0, 'total_events': 0, 'malware_events': 0} }
    combined_stats = {} # { (Type, Family): {'runs': 0, 'total_events': 0, 'malware_events': 0} }
<<<<<<< HEAD
    zero_malware_files = [] # เก็บรายชื่อไฟล์ที่ไม่มี Label 1
=======
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
    
    # ใช้ Multiprocessing Pool ในการประมวลผล
    # maxtasksperchild=1 จะสั่งให้ Process ลูกเกิดใหม่ทุกครั้งหลังจบ 1 งาน เพื่อคืน RAM ให้ระบบ 100%
    with multiprocessing.Pool(processes=num_workers, maxtasksperchild=1) as pool:
        results = list(tqdm(pool.imap_unordered(process_single_file, parquet_files), 
                            total=len(parquet_files), desc="🚀 Processing"))

    # รวมผลลัพธ์จากทุกลูกข่าย (Aggregation)
    for res in results:
        if not res["success"]:
            print(f"\n⚠️ ไม่สามารถอ่านไฟล์ {os.path.basename(res['file'])} ได้: {res['error']}")
            continue
        
        total_events += res["total_events"]
        total_file_size += res["file_size"]
        if num_columns == 0: num_columns = res["num_columns"]
        
        label_counts.update(res["label_counts"])
        opcode_counts.update(res["opcode_counts"])
        missing_counts.update(res["missing_counts"])
        
<<<<<<< HEAD
        if res["malware_events"] == 0:
            zero_malware_files.append((res["file"], res["workload_type"], res["family"]))

=======
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b
        update_nested_stats(type_stats, res["workload_type"], 1, res["total_events"], res["malware_events"])
        update_nested_stats(family_stats, res["family"], 1, res["total_events"], res["malware_events"])
        update_nested_stats(combined_stats, (res["workload_type"], res["family"]), 1, res["total_events"], res["malware_events"])
    
    if total_events == 0:
        print("❌ ไม่มีข้อมูลให้สรุปผล")
        return

    print("\n\n" + "="*60)
    print("📊 สรุปข้อมูลภาพรวมสำหรับการเตรียมทำ ML (Data Summary)")
    print("="*60)
    print(f"🔸 จำนวนเหตุการณ์ทั้งหมด (Total Events): {total_events:,}")
    print(f"🔸 จำนวนคอลัมน์ (Features): {num_columns}")
    total_size_mb = total_file_size / (1024 * 1024)
    avg_size_mb = total_size_mb / len(parquet_files)
    print(f"🔸 ขนาดข้อมูลรวม (Total Dataset Size): {total_size_mb:.2f} MB")
    print(f"🔸 ขนาดไฟล์เฉลี่ย (Average File Size): {avg_size_mb:.2f} MB")
    
    print("\n📌 สถิติแยกตามประเภท Workload (Type Statistics):")
    print(f"{'Workload Type':<20} | {'Runs':<6} | {'Total Events':<15} | {'Malware Events':<15}")
    print("-" * 65)
    for w_type, stats in sorted(type_stats.items()):
        malware_ratio = (stats['malware_events'] / stats['total_events'] * 100) if stats['total_events'] > 0 else 0
        print(f"{w_type[:20]:<20} | {stats['runs']:<6} | {stats['total_events']:>14,} | {stats['malware_events']:>14,} ({malware_ratio:.1f}%)")

    print("\n📌 สรุปสถิติแยกตาม Type และ Family (Detailed Breakdown):")
    print(f"{'Workload Type':<18} | {'Family':<15} | {'Runs':<5} | {'Malware Events':<14}")
    print("-" * 65)
    for (w_type, fam), stats in sorted(combined_stats.items()):
        print(f"{w_type[:18]:<18} | {fam[:15]:<15} | {stats['runs']:<5} | {stats['malware_events']:>14,}")

    print("\n📌 สถิติแยกตามตระกูลมัลแวร์ (Family Statistics):")
    print(f"{'Family':<20} | {'Runs':<6} | {'Total Events':<15} | {'Malware Events':<15}")
    print("-" * 65)
    for fam, stats in sorted(family_stats.items()):
        print(f"{fam[:20]:<20} | {stats['runs']:<6} | {stats['total_events']:>14,} | {stats['malware_events']:>14,}")

    print("\n📌 สัดส่วน Label (0 = Benign/System, 1 = Malware):")
    for label, count in sorted(label_counts.items()):
        print(f"   - Label {label}: {count:,} events ({(count/total_events)*100:.2f}%)")
        
    print("\n📌 สัดส่วนการกระทำ I/O (OpCode 1=Write, 2=Read, etc.):")
    for opcode, count in sorted(opcode_counts.items()):
        print(f"   - OpCode {opcode}: {count:,} events ({(count/total_events)*100:.2f}%)")
    
    print("\n📌 สรุปข้อมูล Missing Values (NaN/Null):")
    has_missing = False
    for col, count in missing_counts.items():
        if count > 0:
            has_missing = True
            print(f"   - {col}: พบข้อมูลหาย {count:,} แถว")
            
    if not has_missing:
        print("   ✅ ข้อมูลสมบูรณ์ดี ไม่มี Missing Values")
<<<<<<< HEAD
        
    print("\n📌 การตรวจสอบ Label 1 (Malware Events):")
    if not zero_malware_files:
        print("   ✅ ทุกโฟลเดอร์มีข้อมูลมัลแวร์ (Label 1 > 0)")
    else:
        print(f"   ⚠️ พบ {len(zero_malware_files)} โฟลเดอร์ที่ไม่มี Label 1 เลย (Malware Events = 0):")
        for filepath, w_type, fam in zero_malware_files:
            folder_name = os.path.basename(os.path.dirname(filepath))
            print(f"      - {folder_name} (Family: {fam}, Type: {w_type})")
=======
>>>>>>> 71bc07b922838001407923f0bb1fbc88b81a0e6b

    # --- ส่วนที่เพิ่ม: บันทึกเป็น CSV แยกตามหัวข้อ ---
    if save_csv:
        print("\n💾 กำลังบันทึกผลสรุปลงไฟล์ CSV...")
        
        # บันทึก Type Stats
        df_type = pd.DataFrame.from_dict(type_stats, orient='index').reset_index()
        df_type.rename(columns={'index': 'Workload Type', 'runs': 'Runs', 'total_events': 'Total Events', 'malware_events': 'Malware Events'}, inplace=True)
        df_type.to_csv("summary_types.csv", index=False, encoding='utf-8-sig')

        # บันทึก Combined Stats (Type + Family)
        combined_list = []
        for (w_type, fam), stats in combined_stats.items():
            combined_list.append({
                'Workload Type': w_type,
                'Family': fam,
                'Runs': stats['runs'],
                'Total Events': stats['total_events'],
                'Malware Events': stats['malware_events']
            })
        df_combined = pd.DataFrame(combined_list)
        df_combined.to_csv("summary_combined.csv", index=False, encoding='utf-8-sig')

        # บันทึก Family Stats
        df_fam = pd.DataFrame.from_dict(family_stats, orient='index').reset_index()
        df_fam.rename(columns={'index': 'Family', 'runs': 'Runs', 'total_events': 'Total Events', 'malware_events': 'Malware Events'}, inplace=True)
        df_fam.to_csv("summary_family.csv", index=False, encoding='utf-8-sig')
        
        # บันทึก Label Stats
        df_lbl = pd.DataFrame.from_dict(label_counts, orient='index').reset_index()
        df_lbl.columns = ['Label', 'Count']
        df_lbl.to_csv("summary_labels.csv", index=False, encoding='utf-8-sig')

        # บันทึก OpCode Stats
        df_op = pd.DataFrame.from_dict(opcode_counts, orient='index').reset_index()
        df_op.columns = ['OpCode', 'Count']
        df_op.to_csv("summary_opcodes.csv", index=False, encoding='utf-8-sig')
        
        print("   ✅ บันทึกไฟล์ summary_types.csv, summary_combined.csv, summary_family.csv, summary_labels.csv และ summary_opcodes.csv เรียบร้อยแล้ว")
    else:
        print("\nℹ️ ข้ามการบันทึกไฟล์ CSV ตามที่กำหนด")
            
    print("\n" + "="*60)
    print("💡 คำแนะนำ: นำข้อมูลสถิติเหล่านี้ไปพิจารณาเรื่องการทำ Downsampling/SMOTE หาก Label มีความไม่สมดุล (Imbalance)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize ML dataset results.")
    parser.add_argument('--csv', action='store_true', help="Enable saving summary to CSV files.")
    args = parser.parse_args()
    
    # เรียกฟังก์ชันโดยส่งค่าจาก Argument
    summarize_data(save_csv=args.csv)