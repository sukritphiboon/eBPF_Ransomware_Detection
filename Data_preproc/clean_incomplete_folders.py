import os
import glob
import shutil
import stat

# กำหนดโฟลเดอร์หลักที่เก็บข้อมูล
TARGET_DIR = "./dataset_malware_collection"

def remove_readonly(func, path, excinfo):
    """ฟังก์ชันช่วยเหลือสำหรับปลดล็อคไฟล์ที่ติด Read-only บน Windows ก่อนลบ"""
    os.chmod(path, stat.S_IWRITE)
    func(path)

def clean_incomplete_folders():
    if not os.path.exists(TARGET_DIR):
        print(f"❌ ไม่พบโฟลเดอร์ {TARGET_DIR}")
        return

    # ค้นหาโฟลเดอร์ที่ขึ้นต้นด้วย RUN_
    search_pattern = os.path.join(TARGET_DIR, "RUN_*")
    all_folders = glob.glob(search_pattern)
    folders_to_delete = []

    for folder in all_folders:
        if os.path.isdir(folder):
            # ตรวจสอบไฟล์สำคัญ ถ้าไม่มี 2 ไฟล์นี้ ถือว่าข้อมูลไม่สมบูรณ์
            parquet_file = os.path.join(folder, "recording.parquet")
            meta_file = os.path.join(folder, "recording_metadata.json")
            
            if not (os.path.exists(parquet_file) and os.path.exists(meta_file)):
                folders_to_delete.append(folder)

    if not folders_to_delete:
        print("✅ ไม่พบโฟลเดอร์ที่ไม่สมบูรณ์ (ทุกโฟลเดอร์มีข้อมูลครบถ้วนครับ)")
        return

    print(f"[*] พบโฟลเดอร์ที่ข้อมูลไม่สมบูรณ์ {len(folders_to_delete)} โฟลเดอร์ ดังนี้:")
    for f in folders_to_delete:
        print(f"   🗑️ {os.path.basename(f)}")
        
    confirm = input("\nคุณต้องการลบโฟลเดอร์เหล่านี้ทิ้งถาวรหรือไม่? (y/n): ")
    if confirm.lower() == 'y':
        for f in folders_to_delete:
            try:
                # ใช้ onerror แทน ignore_errors เพื่อบังคับปลดล็อคไฟล์ก่อนลบ
                shutil.rmtree(f, onerror=remove_readonly)
            except Exception as e:
                print(f"   ⚠️ ไม่สามารถลบ {os.path.basename(f)} ได้ทั้งหมด: {e}")
                
        print(f"✅ ลบข้อมูลขยะสำเร็จทั้งหมด {len(folders_to_delete)} โฟลเดอร์")
    else:
        print("⛔ ยกเลิกการลบครับ")

if __name__ == "__main__":
    clean_incomplete_folders()
