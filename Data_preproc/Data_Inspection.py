import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns

# --- การตั้งค่า ---
# โฟลเดอร์ที่เก็บผลการรัน (Orchestrator output)
# สคริปต์จะค้นหาไฟล์ recording.parquet ที่ใหม่ที่สุดในนี้โดยอัตโนมัติ
SOURCE_DIR = "./dataset_malware_collection"

# หรือระบุพาธไฟล์ Parquet ที่ต้องการวิเคราะห์โดยตรง (ถ้าไม่ต้องการให้ค้นหาอัตโนมัติ)
# หากใส่พาธที่นี่ สคริปต์จะใช้ไฟล์นี้ทันที
# ตัวอย่าง: FILE_TO_INSPECT = "./dataset_malware_collection/RUN_MIXED_Akira_Set1_123456/recording.parquet"
FILE_TO_INSPECT = "" 

def find_latest_run_parquet(source_dir):
    """ค้นหาไฟล์ recording.parquet จากโฟลเดอร์ RUN_* ที่ถูกสร้างล่าสุด"""
    try:
        # ค้นหาโฟลเดอร์ RUN_* ทั้งหมด
        run_folders = glob.glob(os.path.join(source_dir, "RUN_*"))
        if not run_folders:
            return None
        
        # หาโฟลเดอร์ที่ใหม่ที่สุด
        latest_folder = max(run_folders, key=os.path.getmtime)
        
        # หาไฟล์ recording.parquet ในโฟลเดอร์นั้น
        parquet_file = os.path.join(latest_folder, "recording.parquet")
        
        if os.path.exists(parquet_file):
            return parquet_file
        else:
            return None
    except Exception:
        return None

def inspect_and_analyze(file_path):
    """ฟังก์ชันหลักสำหรับโหลด, วิเคราะห์ และแสดงผลข้อมูลจากไฟล์ Parquet"""
    if not file_path or not os.path.exists(file_path):
        print(f"❌ ไม่พบไฟล์ Parquet ที่ระบุหรือหาไม่เจอ: {file_path}")
        return

    print("="*80)
    print(f"🔬 เริ่มการวิเคราะห์ไฟล์: {os.path.basename(os.path.dirname(file_path))}/{os.path.basename(file_path)}")
    print("="*80)

    # 1. โหลดข้อมูลและแสดงข้อมูลพื้นฐาน
    print("\n--- 1. ข้อมูลทั่วไป (General Information) ---\n")
    df = pd.read_parquet(file_path)
    print(f"[*] โหลดข้อมูลสำเร็จ: {len(df):,} แถว | {len(df.columns)} คอลัมน์")
    print(f"[*] ขนาดไฟล์: {os.path.getsize(file_path) / (1024*1024):.2f} MB")
    
    print("\n[+] ประเภทข้อมูลและค่าที่ไม่ใช่ Null (Data Types & Non-Nulls):")
    df.info(verbose=False, memory_usage="deep")

    print("\n[+] ค่าสถิติเบื้องต้นของคอลัมน์ตัวเลข (Numerical Statistics):")
    # ใช้ to_string() เพื่อให้แสดงผลสวยงามใน console
    print(df.describe().to_string())

    print("\n[+] ตัวอย่าง 5 แถวแรกของข้อมูล:")
    print(df.head().to_string())

    # 2. การกระจายตัวของ Label
    print("\n\n--- 2. การกระจายตัวของ Label (Benign vs. Malware) ---\n")
    label_counts = df['Label'].value_counts()
    print(label_counts.to_string())
    
    if len(label_counts) > 1:
        plt.figure(figsize=(8, 6))
        label_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90,
                          labels=['Benign/System (0)', 'Malware (1)'],
                          colors=['skyblue', 'salmon'])
        plt.title('สัดส่วนของ Events ระหว่าง Benign และ Malware')
        plt.ylabel('') # ซ่อนชื่อแกน y
        plt.tight_layout()
        plt.show()

    # 3. การวิเคราะห์ OpCode
    print("\n\n--- 3. การวิเคราะห์พฤติกรรม I/O (OpCode Analysis) ---\n")
    # แปลง OpCode เป็นชื่อที่อ่านง่าย
    opcode_map = {1: 'WRITE', 2: 'READ', 3: 'OPEN', 5: 'RENAME', 8: 'EXEC'}
    df['OpCode_Name'] = df['OpCode'].map(opcode_map).fillna('OTHER')

    print("[+] การกระจายตัวของ OpCode ทั้งหมด:")
    print(df['OpCode_Name'].value_counts().to_string())

    if 1 in df['Label'].unique() and 0 in df['Label'].unique():
        plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x='OpCode_Name', hue='Label', order=df['OpCode_Name'].value_counts().index)
        plt.title('เปรียบเทียบพฤติกรรม OpCode ระหว่าง Malware (1) และ Benign (0)')
        plt.xlabel('Operation Code')
        plt.ylabel('จำนวน Events')
        plt.yscale('log')
        plt.legend(title='Label')
        plt.tight_layout()
        plt.show()

    # 4. การวิเคราะห์ Process และ Path
    print("\n\n--- 4. การวิเคราะห์โปรเซสและเส้นทางไฟล์ (Process & Path Analysis) ---\n")
    print("[+] 10 โปรเซสที่ทำงานบ่อยที่สุด (Top 10 Active Processes):")
    print(df['Process Name'].value_counts().head(10).to_string())

    if 1 in df['Label'].unique():
        malware_df = df[df['Label'] == 1]
        print("\n[+] 10 โปรเซส 'มัลแวร์' ที่ทำงานบ่อยที่สุด:")
        print(malware_df['Process Name'].value_counts().head(10).to_string())
        
        print("\n[+] 10 เส้นทางไฟล์ที่ 'มัลแวร์' เข้าถึงบ่อยที่สุด:")
        print(malware_df['Path Name'].value_counts().head(10).to_string())

    # 5. การกระจายตัวของ Feature ตัวเลข
    print("\n\n--- 5. การกระจายตัวของ Feature ตัวเลข (Numerical Distributions) ---\n")
    
    # สร้าง subplot สำหรับวาดกราฟหลายๆ อัน
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('การกระจายตัวของ Feature ตัวเลข (ใช้ Log Scale เพื่อให้เห็นภาพชัดขึ้น)', fontsize=16)

    # Size (Bytes)
    sns.histplot(np.log1p(df['Size (Bytes)']), bins=50, ax=axes[0], kde=True)
    axes[0].set_title('Size (Bytes) [Log Scale]')
    axes[0].set_xlabel('log(1 + Size)')

    # Offset (Bytes)
    sns.histplot(np.log1p(df['Offset (Bytes)']), bins=50, ax=axes[1], kde=True)
    axes[1].set_title('Offset (Bytes) [Log Scale]')
    axes[1].set_xlabel('log(1 + Offset)')
    
    # Timestamp
    sns.histplot(df['Timestamp'], bins=50, ax=axes[2], kde=True)
    axes[2].set_title('Timestamp (Seconds)')
    axes[2].set_xlabel('Time (s)')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    
    # 6. Feature Engineering (เหมือนเดิม แต่เพิ่มคำอธิบาย)
    print("\n\n--- 6. การสร้าง Feature เพิ่มเติม (Feature Engineering) ---\n")
    print("แปลงข้อมูลดิบให้มีมิติที่ AI อาจเรียนรู้ได้ดีขึ้น:")
    
    ml_df = df.copy()
    
    print("  [1] Time_Delta: ระยะห่างเวลาจากคำสั่งก่อนหน้าของ 'โปรเซสเดียวกัน'")
    ml_df = ml_df.sort_values(by=['Process ID', 'Timestamp'])
    ml_df['Time_Delta'] = ml_df.groupby('Process ID')['Timestamp'].diff().fillna(0.0)
    
    print("  [2] Path_Depth: ความลึกของ Path (จำนวน '/')")
    ml_df['Path_Depth'] = ml_df['Path Name'].apply(lambda x: str(x).count('/'))
    
    print("  [3] Ext_Length: ความยาวของนามสกุลไฟล์")
    def get_ext_length(path):
        ext = os.path.splitext(str(path))[1]
        return len(ext)
    ml_df['Ext_Length'] = ml_df['Path Name'].apply(get_ext_length)
    
    print("  [4] Size_Log: ปรับสเกลของ Size ด้วย Log Transformation")
    ml_df['Size_Log'] = np.log1p(ml_df['Size (Bytes)'])
    
    features_for_ai = ['OpCode', 'Time_Delta', 'Size_Log', 'Path_Depth', 'Ext_Length']
    
    print("[*] ตัวอย่างข้อมูล 5 บรรทัดแรก (หลังทำ Feature Engineering):")
    print(ml_df[features_for_ai + ['Process Name', 'Label']].head().to_string())

    print("\n" + "="*80)
    print("✅ การวิเคราะห์เบื้องต้นเสร็จสมบูรณ์!")
    print("="*80)


if __name__ == "__main__":
    # ตั้งค่าให้กราฟแสดงผลภาษาไทยได้
    try:
        plt.rcParams['font.family'] = 'tahoma' # หรือ 'Leelawadee UI' for Windows
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        print("Warning: ไม่พบฟอนต์ภาษาไทย 'tahoma' อาจแสดงผลตัวอักษรเพี้ยน")

    target_file = FILE_TO_INSPECT
    
    # ถ้าไม่ได้ระบุไฟล์มา ให้ค้นหาไฟล์ล่าสุดอัตโนมัติ
    if not target_file:
        print(f"[*] ไม่ได้ระบุไฟล์เป้าหมาย, กำลังค้นหาไฟล์ล่าสุดใน '{SOURCE_DIR}'...")
        target_file = find_latest_run_parquet(SOURCE_DIR)

    if target_file:
        inspect_and_analyze(target_file)
    else:
        print(f"❌ ไม่สามารถหาไฟล์ 'recording.parquet' ในโฟลเดอร์ '{SOURCE_DIR}' ได้")
        print("💡 คำแนะนำ: ลองตรวจสอบการตั้งค่า SOURCE_DIR หรือระบุไฟล์ที่ต้องการในตัวแปร FILE_TO_INSPECT")