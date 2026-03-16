import os
import glob
import pandas as pd
import numpy as np
import multiprocessing
from collections import Counter
from tqdm import tqdm
import gc
import pyarrow.parquet as pq
import pyarrow.compute as pc
import matplotlib.pyplot as plt

# --- Configuration ---
# แนะนำให้ชี้ไปที่โฟลเดอร์ Dataset ที่ผ่านการคัดกรองและพร้อมเทรนแล้ว
MALWARE_DIR = "./dataset_malware_collection"

# Map รหัส OpCode เป็นชื่อที่อ่านเข้าใจง่าย
OPCODE_MAP = {
    1: 'WRITE', 2: 'READ', 3: 'OPEN', 
    4: 'CLOSE', 5: 'RENAME', 6: 'MMAP', 
    7: 'MSYNC', 8: 'EXEC', 9: 'LSEEK', 0: 'UNKNOWN'
}

def analyze_ransomware_worker(file):
    """Worker function สำหรับวิเคราะห์ EDA ข้อมูลมัลแวร์รายไฟล์"""
    try:
        cols = ['Timestamp', 'Process Name', 'OpCode', 'Size (Bytes)', 'Path Name', 'Label']
        
        # [FIX] ใช้ PyArrow Streaming (Batch) ทยอยอ่านไฟล์ แก้ปัญหา Memory เต็ม และ Pandas Bug
        parquet_file = pq.ParquetFile(file)
        valid_cols = [c for c in cols if c in parquet_file.schema.names]
        
        if 'Label' not in valid_cols:
            return {"success": False, "reason": "No Label column"}
            
        # แยกประเภทการรันจากชื่อโฟลเดอร์/ไฟล์
        run_type = "Mixed Workload" if "RUN_MIXED_" in file else "Ransomware Only"

        min_ts = float('inf')
        max_ts = float('-inf')
        total_bytes = 0
        total_events = 0
        proc_io_counter = Counter()
        ext_hits_counter = Counter()
        opcode_counter = Counter()

        # [ULTIMATE FIX] Streaming แท้ 100%: คำนวณสถิติแบบ Batch-by-Batch
        # จะไม่มีการเก็บข้อมูล DataFrame สะสมไว้ใน List ป้องกัน RAM เต็มเด็ดขาด
        for batch in parquet_file.iter_batches(batch_size=200000, columns=valid_cols):
            mask = pc.equal(batch['Label'], 1)
            filtered_batch = batch.filter(mask)
            
            if filtered_batch.num_rows > 0:
                df = filtered_batch.to_pandas()
                
                # อัปเดตสถิติทันที
                total_events += len(df)
                total_bytes += df['Size (Bytes)'].sum()
                min_ts = min(min_ts, df['Timestamp'].min())
                max_ts = max(max_ts, df['Timestamp'].max())
                
                proc_io_counter.update(df.groupby('Process Name')['Size (Bytes)'].sum().to_dict())
                opcode_counter.update(df['OpCode'].value_counts().to_dict())
                
                exts = df['Path Name'].str.extract(r'(\.[a-zA-Z0-9]+)$')[0].str.lower()
                ext_hits_counter.update(exts.value_counts().to_dict())
                del df
                
            del batch, mask, filtered_batch
            
        if total_events == 0:
            return {"success": False, "reason": "No malware events"}

        duration = max_ts - min_ts
        event_density = total_events / duration if duration > 0 else 0

        return {
            "success": True,
            "run_type": run_type,
            "events": total_events,
            "total_bytes": total_bytes,
            "duration": duration,
            "proc_io": dict(proc_io_counter.most_common(50)),
            "ext_hits": dict(ext_hits_counter.most_common(20)),
            "opcode_counts": dict(opcode_counter),
            "event_density": event_density,
            "avg_io_size": total_bytes / total_events if total_events > 0 else 0
        }
    except Exception as e:
        return {"success": False, "error": str(e), "file": file}

def run_ransomware_eda():
    print(f"💀 Starting Ransomware EDA on: {MALWARE_DIR}")
    
    files = glob.glob(os.path.join(MALWARE_DIR, "**", "recording*.parquet"), recursive=True)
    
    if not files:
        print("❌ No parquet files found in the specified directory.")
        return

    # ป้องกัน RAM เต็ม โดยบังคับลดจำนวน Worker ลงเหลือไม่เกิน 4 คอร์
    num_workers = min(4, max(1, multiprocessing.cpu_count() // 3))
    print(f"📦 Found {len(files)} files. Processing with {num_workers} workers...")

    # --- Aggregation Variables ---
    stats = {
        "Ransomware Only": {"valid_runs": 0, "events": 0, "bytes": 0, "proc_io": Counter(), "ext_hits": Counter(), "opcode_counts": Counter(), "densities": [], "io_sizes": []},
        "Mixed Workload": {"valid_runs": 0, "events": 0, "bytes": 0, "proc_io": Counter(), "ext_hits": Counter(), "opcode_counts": Counter(), "densities": [], "io_sizes": []}
    }
    
    error_reasons = Counter()
    total_processed_events = 0

    with multiprocessing.Pool(processes=num_workers, maxtasksperchild=1) as pool:
        # [FIX 2] ถอด list() ออก เพื่อให้ทำงานแบบ Streaming (ทยอยบวกสถิติทีละไฟล์ แล้วลบทิ้งทันที)
        for res in tqdm(pool.imap_unordered(analyze_ransomware_worker, files), total=len(files), desc="📊 Analyzing Malware"):
            if res and res.get("success"):
                rt = res["run_type"]
                stats[rt]["valid_runs"] += 1
                stats[rt]["events"] += res["events"]
                stats[rt]["bytes"] += res["total_bytes"]
                stats[rt]["proc_io"].update(res["proc_io"])
                stats[rt]["ext_hits"].update(res["ext_hits"])
                stats[rt]["opcode_counts"].update(res["opcode_counts"])
                stats[rt]["densities"].append(res["event_density"])
                stats[rt]["io_sizes"].append(res["avg_io_size"])
                
                total_processed_events += res["events"]
            elif res and not res.get("success"):
                # เก็บสาเหตุที่แท้จริงของการอ่านไฟล์ไม่สำเร็จเพื่อรายงาน
                reason = res.get("error") or res.get("reason") or "Unknown Error"
                error_reasons[reason] += 1

    if total_processed_events == 0:
        print("❌ No valid malware events (Label 1) found in the datasets.")
        if error_reasons:
            print("\n⚠️ สาเหตุที่ถูกข้าม (สาเหตุที่ทำให้ไม่พบข้อมูลมัลแวร์):")
            for reason, count in error_reasons.most_common():
                print(f"   - {reason} (พบใน {count} ไฟล์)")
        return

    # --- Report Output ---
    for rt in ["Ransomware Only", "Mixed Workload"]:
        s = stats[rt]
        if s["events"] == 0:
            continue

        print("\n" + "="*70)
        print(f"🦠 RANSOMWARE BEHAVIORAL REPORT ({rt.upper()})")
        print("="*70)
        print(f"🔹 Evaluated Runs        : {s['valid_runs']:,} files containing malware events")
        print(f"🔹 Total Malware Events  : {s['events']:,} events")
        print(f"🔹 Total Data Impacted   : {s['bytes'] / (1024**3):.2f} GB")
        print(f"🔹 Avg Attack Density    : {np.mean(s['densities']):.2f} events/sec")
        print(f"🔹 Avg I/O Operation Size: {np.mean(s['io_sizes']) / 1024:.2f} KB")
        
        print("\n⚔️ OPCODE BEHAVIOR BREAKDOWN:")
        print(f"{'Operation':<15} | {'Event Count':>15} | {'% of Total':>10}")
        print("-" * 46)
        for code, count in s['opcode_counts'].most_common():
            op_name = OPCODE_MAP.get(code, f"CODE_{code}")
            pct = (count / s['events']) * 100
            print(f"{op_name:<15} | {count:>15,} | {pct:>9.2f}%")

        print("\n🔝 TOP 10 RANSOMWARE PROCESSES BY I/O VOLUME:")
        print(f"{'Process Name':<25} | {'Data Volume (MB)':>18}")
        print("-" * 46)
        for proc, val in s['proc_io'].most_common(10):
            print(f"{proc[:25]:<25} | {val / (1024**2):>18,.2f} MB")

        print("\n📂 TOP 10 TARGETED/GENERATED FILE EXTENSIONS:")
        print(f"{'Extension':<25} | {'Hit Count':>18}")
        print("-" * 46)
        for ext, count in s['ext_hits'].most_common(10):
            print(f"{ext:<25} | {count:>18,}")

        print("\n💡 Insights for ML Feature Engineering:")
        
        write_pct = (s['opcode_counts'].get(1, 0) / s['events']) * 100
        rename_pct = (s['opcode_counts'].get(5, 0) / s['events']) * 100
        read_pct = (s['opcode_counts'].get(2, 0) / s['events']) * 100
        
        print(f"   - [Pattern Hint] สัดส่วนการทำงานหลักคือ Read: {read_pct:.1f}%, Write: {write_pct:.1f}%, Rename: {rename_pct:.1f}%")
        
        if rename_pct > 5:
            print(f"   - [Anomaly] มีการใช้คำสั่ง RENAME สูงมาก ({rename_pct:.1f}%) ซึ่งผิดปกติเมื่อเทียบกับแอปทั่วไป")
            
        suspicious_exts = [ext for ext, _ in s['ext_hits'].most_common(5) if ext not in ['.txt', '.pdf', '.png', '.jpg', '.doc', '.docx']]
        if suspicious_exts:
            print(f"   - [IOCs] พบการใช้นามสกุลไฟล์น่าสงสัยบ่อยครั้ง เช่น: {', '.join(suspicious_exts)}")
            
        print(f"   - [Velocity] ความหนาแน่นเฉลี่ยอยู่ที่ {np.mean(s['densities']):.1f} Events/Sec")
        print("="*70)
        
    # --- Plotting Bar Chart (สร้างกราฟเปรียบเทียบ) ---
    all_opcodes = set(stats["Ransomware Only"]["opcode_counts"].keys()).union(set(stats["Mixed Workload"]["opcode_counts"].keys()))
    if all_opcodes:
        sorted_opcodes = sorted(list(all_opcodes))
        labels = [OPCODE_MAP.get(code, f"CODE_{code}") for code in sorted_opcodes]
        
        # คำนวณเป็น % แยกตามโหมด
        ro_pcts = [(stats["Ransomware Only"]["opcode_counts"].get(code, 0) / stats["Ransomware Only"]["events"] * 100) if stats["Ransomware Only"]["events"] > 0 else 0 for code in sorted_opcodes]
        mx_pcts = [(stats["Mixed Workload"]["opcode_counts"].get(code, 0) / stats["Mixed Workload"]["events"] * 100) if stats["Mixed Workload"]["events"] > 0 else 0 for code in sorted_opcodes]
        
        x = np.arange(len(labels))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width/2, ro_pcts, width, label='Ransomware Only', color='indianred')
        rects2 = ax.bar(x + width/2, mx_pcts, width, label='Mixed Workload', color='steelblue')
        
        ax.set_ylabel('Percentage (%)')
        ax.set_title('OpCode Distribution: Ransomware Only vs Mixed Workload')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.legend()
        
        # ฟังก์ชันสำหรับแปะตัวเลขเปอร์เซ็นต์บนแท่งกราฟ
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                if height > 0.1: # ไม่แปะเลขถ้าค่าน้อยกว่า 0.1% จะได้ไม่รก
                    ax.annotate(f'{height:.1f}%',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3), # ขยับขึ้น 3 points
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=8)
        autolabel(rects1)
        autolabel(rects2)
        
        fig.tight_layout()
        plt.savefig('opcode_comparison_chart.png', dpi=300)
        print(f"\n📊 สร้างกราฟเปรียบเทียบพฤติกรรมสำเร็จ! บันทึกไฟล์รูปภาพไว้ที่: opcode_comparison_chart.png\n")

if __name__ == "__main__":
    # ป้องกันปัญหา Multiprocessing บน Windows
    multiprocessing.freeze_support()
    run_ransomware_eda()