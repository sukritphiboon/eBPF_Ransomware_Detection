import os
import glob

# กำหนดโฟลเดอร์หลักที่เก็บข้อมูล
TARGET_DIR = "./dataset_malware_collection"

def rename_alone_folders():
    if not os.path.exists(TARGET_DIR):
        print(f"❌ ไม่พบโฟลเดอร์ {TARGET_DIR}")
        return

    # ค้นหาโฟลเดอร์ทั้งหมดที่มีคำว่า RUN_ALONE_
    search_pattern = os.path.join(TARGET_DIR, "RUN_ALONE_*")
    folders_to_rename = glob.glob(search_pattern)

    if not folders_to_rename:
        print("✅ ไม่พบโฟลเดอร์ที่มีคำว่า 'RUN_ALONE_' ให้แก้ไขแล้วครับ")
        return

    print(f"[*] พบโฟลเดอร์ที่ต้องแก้ไข {len(folders_to_rename)} โฟลเดอร์...\n")

    success_count = 0
    for old_path in folders_to_rename:
        if os.path.isdir(old_path):
            dir_name = os.path.basename(old_path)
            new_name = dir_name.replace("RUN_ALONE_", "RUN_")
            new_path = os.path.join(TARGET_DIR, new_name)
            
            try:
                os.rename(old_path, new_path)
                print(f"   🔄 {dir_name}  ->  {new_name}")
                success_count += 1
            except Exception as e:
                print(f"   ❌ Error เปลี่ยนชื่อ {dir_name}: {e}")
                
    print("\n" + "="*60)
    print(f"✅ เสร็จสิ้น! เปลี่ยนชื่อสำเร็จ {success_count}/{len(folders_to_rename)} โฟลเดอร์")

if __name__ == "__main__":
    rename_alone_folders()