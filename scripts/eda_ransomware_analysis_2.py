import os
import glob
import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
DATA_DIR = "./dataset_malware_collection"

def analyze_malware_dataset():
    print("="*75)
    print("🦠 MALWARE COLLECTION - EXPLORATORY DATA ANALYSIS (EDA V2)")
    print("="*75)

    if not os.path.exists(DATA_DIR):
        print(f"❌ ไม่พบโฟลเดอร์ {DATA_DIR} กรุณาตรวจสอบพาธ")
        return

    # ค้นหาโฟลเดอร์ย่อยทั้งหมด (แต่ละโฟลเดอร์คือ 1 รัน)
    run_folders = [f.path for f in os.scandir(DATA_DIR) if f.is_dir()]
    
    if not run_folders:
        print(f"❌ ไม่พบโฟลเดอร์ย่อยใน {DATA_DIR}")
        return

    # ตัวแปรเก็บสถิติ
    total_runs = len(run_folders)
    valid_runs = 0
    empty_or_failed_runs = 0
    total_malware_events = 0
    
    mode_counts = {"RUN_STANDALONE": 0, "RUN_MIXED": 0, "UNKNOWN": 0}
    
    # เก็บสถิติแยกตามตระกูล
    family_stats = defaultdict(lambda: {"standalone": 0, "mixed": 0, "events": 0})
    failed_folders = []

    # [NEW] ตัวแปรสำหรับ Deep Dive Analysis
    mixed_stats = {'runs': 0, 'total': 0, '7z': 0, 'malware': 0, 'other': 0}
    standalone_stats = {'runs': 0, 'total': 0, 'malware': 0, 'other': 0}

    print(f"[*] พบโฟลเดอร์การทดสอบทั้งหมด {total_runs} รอบ กำลังสแกนข้อมูลเชิงลึก...\n")

    for folder in tqdm(run_folders, desc="Analyzing Runs"):
        folder_name = os.path.basename(folder)
        
        # 1. พยายามสกัด Mode และ Family จากชื่อโฟลเดอร์
        parts = folder_name.split('_')
        mode = "UNKNOWN"
        family = "Unknown"
        
        if len(parts) >= 2 and parts[0] == "RUN":
            if parts[1] == "MIXED":
                mode = "RUN_MIXED"
                if len(parts) >= 3:
                    family = parts[2].strip().title()
            elif parts[1] == "ALONE":
                mode = "RUN_STANDALONE"
                if len(parts) >= 3:
                    family = parts[2].strip().title()
            else:
                mode = "RUN_STANDALONE"
                family = parts[1].strip().title()

        # 2. ค้นหาไฟล์ recording*.parquet
        parquet_files = glob.glob(os.path.join(folder, "recording*.parquet"))
        
        if not parquet_files:
            empty_or_failed_runs += 1
            failed_folders.append(folder_name)
            continue
            
        # 3. โหลดข้อมูลบางส่วนเข้า RAM เพื่อวิเคราะห์ Deep Dive
        df_list = []
        for p_file in parquet_files:
            try:
                # โหลดเฉพาะคอลัมน์ที่จำเป็นเพื่อประหยัด RAM
                df = pd.read_parquet(p_file, columns=['Process Name', 'Label'])
                df_list.append(df)
            except Exception as e:
                # Fallback เผื่อชื่อคอลัมน์เพี้ยน
                try:
                    df = pd.read_parquet(p_file)
                    df_list.append(df)
                except:
                    pass
                
        if df_list:
            full_df = pd.concat(df_list, ignore_index=True)
            run_events = len(full_df)
            
            if run_events > 0:
                valid_runs += 1
                total_malware_events += run_events
                
                # อัปเดตสถิติพื้นฐาน
                mode_counts[mode] += 1
                if mode == "RUN_STANDALONE":
                    family_stats[family]["standalone"] += 1
                elif mode == "RUN_MIXED":
                    family_stats[family]["mixed"] += 1
                family_stats[family]["events"] += run_events

                # --- [NEW] DEEP DIVE LOGIC ---
                proc_col = 'Process Name' if 'Process Name' in full_df.columns else ('ProcessName' if 'ProcessName' in full_df.columns else None)
                label_col = 'Label' if 'Label' in full_df.columns else None

                malware_events = 0
                events_7z = 0
                events_other = 0

                if label_col:
                    malware_events = (full_df[label_col] == 1).sum()
                
                if proc_col:
                    # ค้นหา 7z (และต้องแน่ใจว่าไม่ใช่ Label 1)
                    is_7z = full_df[proc_col].astype(str).str.contains('7z', case=False, na=False)
                    if label_col:
                        is_7z = is_7z & (full_df[label_col] == 0)
                    events_7z = is_7z.sum()

                events_other = run_events - malware_events - events_7z

                if mode == "RUN_MIXED":
                    mixed_stats['runs'] += 1
                    mixed_stats['total'] += run_events
                    mixed_stats['7z'] += events_7z
                    mixed_stats['malware'] += malware_events
                    mixed_stats['other'] += events_other
                elif mode == "RUN_STANDALONE":
                    standalone_stats['runs'] += 1
                    standalone_stats['total'] += run_events
                    standalone_stats['malware'] += malware_events
                    standalone_stats['other'] += events_other

            else:
                empty_or_failed_runs += 1
                failed_folders.append(folder_name)
        else:
            empty_or_failed_runs += 1
            failed_folders.append(folder_name + " (Unreadable)")

    # ==========================================
    # 📊 พิมพ์รายงานสรุปผล
    # ==========================================
    print("\n" + "="*75)
    print("📊 1. OVERALL SUMMARY (ภาพรวมข้อมูลมัลแวร์)")
    print("="*75)
    print(f"📁 จำนวนโฟลเดอร์ทั้งหมด : {total_runs:,} รัน")
    print(f"✅ โฟลเดอร์ที่มีข้อมูล    : {valid_runs:,} รัน")
    print(f"❌ โฟลเดอร์ที่ล้มเหลว/ว่าง: {empty_or_failed_runs:,} รัน")
    print(f"📝 รวม I/O Events ทั้งหมด: {total_malware_events:,} แถว")

    print("\n" + "="*75)
    print("⚖️ 2. EXECUTION MODE DISTRIBUTION (สัดส่วนโหมดการรัน)")
    print("="*75)
    print(f"🔹 RUN_STANDALONE (มัลแวร์เพียวๆ) : {mode_counts['RUN_STANDALONE']} รัน")
    print(f"🔹 RUN_MIXED      (รันปนกับคนดี)  : {mode_counts['RUN_MIXED']} รัน")
    if mode_counts['UNKNOWN'] > 0:
        print(f"🔸 ตั้งชื่อโฟลเดอร์ผิดรูปแบบ       : {mode_counts['UNKNOWN']} รัน")

    print("\n" + "="*75)
    print("🦠 3. MALWARE FAMILY BREAKDOWN (แยกตามตระกูล)")
    print("="*75)
    print(f"{'Family Name':<20} | {'STANDALONE':<12} | {'RUN_MIXED':<12} | {'Total Events':<15}")
    print("-" * 65)
    
    sorted_families = sorted(family_stats.items(), key=lambda x: (x[1]['standalone'] + x[1]['mixed']), reverse=True)
    for fam, stats in sorted_families:
        print(f"{fam:<20} | {stats['standalone']:<12,} | {stats['mixed']:<12,} | {stats['events']:<15,}")

    # ==========================================
    # 🔍 DEEP DIVE SECTION
    # ==========================================
    print("\n" + "="*75)
    print("🔍 4. SIGNAL-TO-NOISE ANALYSIS (วิเคราะห์เชิงลึก: โดน 7z กลบหรือไม่?)")
    print("="*75)
    
    if mixed_stats['total'] > 0:
        t_mix = mixed_stats['total']
        print("[MIXED MODE STATS]")
        print(f"Total Events  : {t_mix:,}")
        print(f" 🔴 Malware   : {mixed_stats['malware']:>12,} ({mixed_stats['malware']/t_mix:>6.2%}) <- สัญญาณโจร")
        print(f" 🟢 7z Noise  : {mixed_stats['7z']:>12,} ({mixed_stats['7z']/t_mix:>6.2%}) <- สัญญาณรบกวนหนัก")
        print(f" 🔵 Other OS  : {mixed_stats['other']:>12,} ({mixed_stats['other']/t_mix:>6.2%}) <- ระบบทั่วไป")
        
        print("-" * 50)
        if mixed_stats['7z'] / t_mix > 0.85:
            print("⚠️ WARNING: 7z กินสัดส่วนเยอะเกินไป (>85%)! อาจทำให้ AI เกิดปัญหา Class Imbalance หนัก")
            print("💡 ข้อเสนอแนะ: ในตอนเทรน AI อาจจะต้องสุ่มลด (Downsample) ข้อมูลของโปรเซส 7z ลงครับ")
        elif mixed_stats['malware'] / t_mix < 0.01:
            print("⚠️ WARNING: สัญญาณมัลแวร์น้อยกว่า 1% (Signal Dilution) AI อาจจะแยกแยะได้ยาก")
        else:
            print("✅ BALANCE OK: สัดส่วนข้อมูลมีความท้าทาย (Noisy) แต่อยู่ในเกณฑ์ที่ AI น่าจะเรียนรู้ได้ครับ")
    else:
        print("ไม่มีข้อมูล RUN_MIXED ให้วิเคราะห์")

    if standalone_stats['total'] > 0:
        print("\n[STANDALONE MODE STATS]")
        t_std = standalone_stats['total']
        print(f"Total Events  : {t_std:,}")
        print(f" 🔴 Malware   : {standalone_stats['malware']:>12,} ({standalone_stats['malware']/t_std:>6.2%})")
        print(f" 🔵 Other OS  : {standalone_stats['other']:>12,} ({standalone_stats['other']/t_std:>6.2%})")

    if failed_folders:
        print("\n" + "="*75)
        print("🚨 5. WARNINGS (ตัวอย่างโฟลเดอร์ที่ไม่มีข้อมูล / มัลแวร์อาจไม่ทำงาน)")
        print("="*75)
        for bad_folder in failed_folders[:10]:
            print(f"   - {bad_folder}")
        if len(failed_folders) > 10:
            print(f"   ... และโฟลเดอร์อื่นๆ อีก {len(failed_folders) - 10} รายการ")

if __name__ == "__main__":
    analyze_malware_dataset()