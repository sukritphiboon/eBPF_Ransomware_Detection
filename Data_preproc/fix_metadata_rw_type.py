import os
import glob
import json

# กำหนดโฟลเดอร์หลักที่เก็บข้อมูล Dataset
DATA_DIR = "./dataset_malware_collection"

def fix_metadata_rw():
    print(f"🔍 เริ่มต้นตรวจสอบและแก้ไขไฟล์ Metadata ใน: {DATA_DIR}\n")
    
    search_pattern = os.path.join(DATA_DIR, "RUN_*", "recording_metadata.json")
    meta_files = glob.glob(search_pattern)
    
    updated_count = 0
    for meta_file in meta_files:
        try:
            with open(meta_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if data.get("Type") == "RW":
                data["Type"] = "Ransomware Only"
                with open(meta_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4)
                print(f"✅ แก้ไขสำเร็จ: {os.path.basename(os.path.dirname(meta_file))}")
                updated_count += 1
        except Exception as e:
            print(f"❌ ไม่สามารถเข้าถึงไฟล์ {meta_file}: {e}")
    
    print(f"\n✨ เสร็จสิ้น! แก้ไขไฟล์ที่บันทึกผิดไปทั้งหมด {updated_count} ไฟล์")

if __name__ == "__main__":
    fix_metadata_rw()