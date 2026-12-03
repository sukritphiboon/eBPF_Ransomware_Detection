import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path
import gc

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
DATASET_DIR = Path("./dataset_final_for_ai")
MIN_EVENTS_FOR_SEQUENCE = 50

# รายชื่อโปรเซสของระบบปฏิบัติการที่ "ไม่มีทางเป็นมัลแวร์" แน่นอน (System Whitelist)
SYSTEM_WHITELIST = [
    'pkill', 'snapd', 'sh', 'dpkg', 'awk', 'apparmor_parser', 
    'systemd', 'kworker', 'sshd', 'bash', 'sudo', 'grep', 
    'find', 'ls', 'sleep', 'timeout', 'setsid', 'pgrep', 'wc',
    'systemd-journal', 'rsyslogd', 'cron'
]

def run_doctor_and_readiness():
    if not DATASET_DIR.exists():
        print(f"❌ ไม่พบโฟลเดอร์: {DATASET_DIR}")
        return

    # ==========================================
    # 🛠️ PHASE 1: DATA LEAKAGE AUTO-FIX & LABEL AUDIT
    # ==========================================
    print("="*75)
    print("🛠️ PHASE 1: DATA LEAKAGE AUTO-FIX & LABEL AUDIT (ซ่อมแซมและตรวจสอบป้ายกำกับ)")
    print("="*75)
    
    # ค้นหาเฉพาะไฟล์ในโฟลเดอร์มัลแวร์ (ข้าม Benign_Only)
    malware_files = [f for f in DATASET_DIR.rglob("*recording*.parquet") if "Benign_Only" not in str(f)]
    total_fixed = 0
    process_stats = defaultdict(lambda: {'label_1': 0, 'label_0': 0})
    
    if malware_files:
        print(f"[*] กำลังสแกนและซ่อมแซมไฟล์มัลแวร์จำนวน {len(malware_files)} ไฟล์...\n")
        for f_path in tqdm(malware_files, desc="Fixing & Auditing Labels"):
            try:
                # โหลดเต็มไฟล์เพื่อใช้ในการเซฟทับได้สมบูรณ์
                df = pd.read_parquet(f_path)
                if df.empty: continue
                
                # --- 1.1 Auto-Fix Labels (แก้ Data Leakage) ---
                if 'Process Name' in df.columns:
                    mask_wrong = (df['Label'] == 1) & (df['Process Name'].isin(SYSTEM_WHITELIST))
                    fix_count = mask_wrong.sum()
                    
                    if fix_count > 0:
                        df.loc[mask_wrong, 'Label'] = 0
                        df.to_parquet(f_path, index=False) # เซฟทับไฟล์เดิมทันที
                        total_fixed += fix_count
                    
                    # --- 1.2 Collect Label Stats (เก็บสถิติ) ---
                    grouped = df.groupby(['Process Name', 'Label']).size().unstack(fill_value=0)
                    for proc_name, row in grouped.iterrows():
                        proc_str = str(proc_name)
                        if 1 in row: process_stats[proc_str]['label_1'] += row[1]
                        if 0 in row: process_stats[proc_str]['label_0'] += row[0]

                del df
                gc.collect()
            except Exception as e:
                print(f"\n[!] Error processing {f_path.name}: {e}")

        # สรุปผล Phase 1
        if total_fixed > 0:
            print(f"\n✅ ซ่อมแซมสำเร็จ: ปลดป้ายมัลแวร์ให้โปรเซสระบบ (Data Leakage) ทั้งหมด {total_fixed:,} เหตุการณ์")
        else:
            print("\n✅ ข้อมูลสะอาดอยู่แล้ว: ไม่พบ Data Leakage ในโปรเซสระบบ (ไม่ต้องซ่อมแซม)")

        print("\n🚨 TOP 15 PROCESSES ที่เป็นมัลแวร์ของจริง (Label = 1)")
        print("-" * 65)
        print(f"{'Process Name':<25} | {'Label=1 (Malware)':<18} | {'Label=0 (Benign)':<18}")
        print("-" * 65)
        suspects = {k: v for k, v in process_stats.items() if v['label_1'] > 0}
        sorted_suspects = sorted(suspects.items(), key=lambda x: x[1]['label_1'], reverse=True)
        for proc, stats in sorted_suspects[:15]:
            print(f"{proc:<25} | {stats['label_1']:<18,} | {stats['label_0']:<18,}")
    else:
        print("[-] ไม่พบไฟล์มัลแวร์ให้ตรวจสอบ")

    # ==========================================
    # 🤖 PHASE 2: AI DATASET READINESS AUDIT 
    # ==========================================
    print("\n\n" + "="*75)
    print("🤖 PHASE 2: AI DATASET READINESS AUDIT (ตรวจสอบความพร้อมก่อนเทรน V3)")
    print("="*75)
    
    total_files = 0
    total_events = 0
    errors = {
        "missing_cols": [],
        "too_small": [],
        "missing_label_1": [],
        "nan_values": [],
        "corrupted": [],
        "malware_too_short": [],
        "bad_paths": []
    }
    family_stats = defaultdict(lambda: {"rounds": 0, "events": 0})
    
    # อ่านใหม่ทั้งหมดรวมถึง Benign
    all_parquet_files = list(DATASET_DIR.rglob("*recording*.parquet"))
    print(f"[*] ตรวจพบไฟล์ .parquet ทั้งหมด {len(all_parquet_files)} ไฟล์ เริ่มการสแกนเชิงลึก...\n")

    target_cols = ['OpCode', 'Process ID', 'Timestamp', 'Label', 'Size (Bytes)', 'Path Name']

    for f_path in tqdm(all_parquet_files, desc="Auditing Dataset Health"):
        try:
            try:
                rel_path = f_path.relative_to(DATASET_DIR)
                family_name = rel_path.parts[0] 
            except ValueError:
                family_name = "Unknown"

            # ใช้ PyArrow ดึงข้อมูลเบื้องต้นเพื่อความไว
            parquet_file = pq.ParquetFile(f_path)
            num_rows = parquet_file.metadata.num_rows
            
            family_stats[family_name]["rounds"] += 1
            family_stats[family_name]["events"] += num_rows
            total_files += 1
            total_events += num_rows

            df_cols = parquet_file.schema.names
            missing_cols = [c for c in target_cols if c not in df_cols]
            if missing_cols:
                errors["missing_cols"].append(str(f_path))
                continue 

            if num_rows < MIN_EVENTS_FOR_SEQUENCE:
                errors["too_small"].append(str(f_path))
                continue

            # โหลดเฉพาะคอลัมน์สำคัญมาสแกนหา NaN
            df = pd.read_parquet(f_path, columns=target_cols)

            check_nan_cols = ['OpCode', 'Process ID', 'Timestamp', 'Label', 'Size (Bytes)']
            if df[check_nan_cols].isnull().any().any():
                errors["nan_values"].append(str(f_path))
                
            # ตรวจสอบรูปแบบ Path (ต้องขึ้นต้นด้วย / เพื่อให้คำนวณ Path_Depth ได้ถูกต้อง)
            sample_paths = df['Path Name'].dropna().astype(str).head(100)
            if any(not p.startswith('/') for p in sample_paths if p.strip() != '' and not p.startswith('[')):
                errors["bad_paths"].append(str(f_path))

            # ต้องเจอมัลแวร์ในไฟล์ที่ไม่ใช่ Benign
            if "Benign" not in family_name:
                malware_df = df[df['Label'] == 1]
                if malware_df.empty:
                    errors["missing_label_1"].append(str(f_path))
                else:
                    # ตรวจสอบว่า Process มัลแวร์ที่ยาวที่สุด มีเกิน MIN_EVENTS_FOR_SEQUENCE หรือไม่
                    max_mw_events = malware_df['Process ID'].value_counts().max()
                    if max_mw_events < MIN_EVENTS_FOR_SEQUENCE:
                        errors["malware_too_short"].append(str(f_path))

        except Exception as e:
            print(f"\n⚠️ Error reading {f_path.name}: {e}")
            errors["corrupted"].append(str(f_path))

    # ==========================================
    # 📊 REPORT GENERATION
    # ==========================================
    print("\n" + "="*75)
    print("📊 1. DATASET DISTRIBUTION SUMMARY (สถิติการกระจายตัว)")
    print("="*75)
    print(f"รวมเหตุการณ์ทั้งหมด: {total_events:,} Events จาก {total_files:,} ไฟล์\n")
    
    print(f"{'Malware Family':<20} | {'Rounds (Files)':<15} | {'Total I/O Events':<20}")
    print("-" * 60)
    for fam, stat in sorted(family_stats.items(), key=lambda x: x[1]['rounds'], reverse=True):
        print(f"{fam:<20} | {stat['rounds']:<15,} | {stat['events']:<20,}")

    print("\n" + "="*75)
    print("🚨 2. HEALTH & QUALITY AUDIT (ข้อผิดพลาดที่พบ)")
    print("="*75)
    
    is_healthy = True

    if errors["missing_cols"]:
        is_healthy = False
        print(f"❌ ขาดคอลัมน์ที่จำเป็นสำหรับ AI: {len(errors['missing_cols'])} ไฟล์")
    else:
        print("✅ มีคอลัมน์ที่ AI ต้องการครบถ้วนทุกไฟล์ (Schema OK)")

    if errors["nan_values"]:
        is_healthy = False
        print(f"❌ พบค่าว่าง (NaN/Null) ในคอลัมน์ตัวเลข: {len(errors['nan_values'])} ไฟล์")
    else:
        print("✅ ไม่พบค่าว่างในคอลัมน์สำคัญ (No Missing Values)")

    if errors["missing_label_1"]:
        is_healthy = False
        print(f"❌ ไฟล์มัลแวร์ แต่ไม่มี Label 1 (Malware ไม่ทำงาน): {len(errors['missing_label_1'])} ไฟล์")
    else:
        print("✅ Label 1 ปรากฏในกลุ่ม Malware ครบถ้วน")

    if errors["malware_too_short"]:
        is_healthy = False
        print(f"❌ มัลแวร์มีเหตุการณ์น้อยกว่า {MIN_EVENTS_FOR_SEQUENCE} บรรทัดต่อ Process (AI จะตัดทิ้ง): {len(errors['malware_too_short'])} ไฟล์")
    else:
        print(f"✅ มัลแวร์ทุกไฟล์มีขนาดเพียงพอต่อการสร้าง Sequence (>={MIN_EVENTS_FOR_SEQUENCE})")

    if errors["bad_paths"]:
        is_healthy = False
        print(f"❌ รูปแบบ Path Name ไม่สมบูรณ์ (ไม่ได้ขึ้นต้นด้วย '/'): {len(errors['bad_paths'])} ไฟล์ (ควรนำไปรัน fix_benign_paths.py)")

    if errors["too_small"]:
        is_healthy = False
        print(f"❌ ไฟล์เล็กเกินไป (เหตุการณ์น้อยกว่า {MIN_EVENTS_FOR_SEQUENCE}): {len(errors['too_small'])} ไฟล์")
    else:
        print(f"✅ ทุกไฟล์มีขนาดเพียงพอต่อการสร้าง Sequence ({MIN_EVENTS_FOR_SEQUENCE})")

    if errors["corrupted"]:
        is_healthy = False
        print(f"❌ ไฟล์เสียหาย (Corrupted/Unreadable): {len(errors['corrupted'])} ไฟล์")

    print("\n" + "="*75)
    print("🧠 3. AI READINESS VERDICT (สรุปความพร้อม)")
    print("="*75)
    
    if is_healthy:
        print("🎉 สรุป: ข้อมูลสมบูรณ์แบบ (PERFECT STATE)!")
        print("คุณสามารถรันสคริปต์เทรนโมเดล (train_ulstm_production.py) ได้อย่างมั่นใจเต็ม 100% ครับ!")
    else:
        print("⚠️ สรุป: พบจุดบกพร่องบางประการ")
        print("คำแนะนำ: ควรลบไฟล์ที่มีปัญหาเหล่านี้ออกจากโฟลเดอร์ dataset_final_for_ai ก่อนเทรนครับ:")
        
        all_err_files = []
        for v in errors.values(): all_err_files.extend(v)
        
        for bad_file in list(set(all_err_files))[:5]:
            print(f"  - {bad_file}")

if __name__ == "__main__":
    run_doctor_and_readiness()