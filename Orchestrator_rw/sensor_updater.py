from pathlib import Path
import config

def update_sensor(orch):
    """อัปโหลดโค้ด Sensor เวอร์ชันล่าสุดไปยัง VM (Auto-Update)"""
    # ลำดับการค้นหาไฟล์: โฟลเดอร์ปัจจุบัน -> โฟลเดอร์เดียวกับสคริปต์ -> โฟลเดอร์โปรเจกต์ข้างเคียง
    candidates = [
        Path("sensor_full.py"),
        Path(__file__).parent / "sensor_full.py",
        Path(__file__).parent.parent / "Orchestrator_Benign" / "sensor_full.py"
    ]
    
    local_sensor = next((p for p in candidates if p.exists()), None)
    
    if local_sensor:
        print(f"      📤 Updating Sensor Code: {local_sensor.name} -> VM...")
        try:
            client = orch.get_ssh()
            with client.open_sftp() as sftp:
                sftp.put(str(local_sensor), "/tmp/sensor_full_upload.py")
            
            # ย้ายไฟล์จาก /tmp ไปยังปลายทางและกำหนดสิทธิ์ (ต้องใช้ sudo)
            # เรียกใช้ _exec_cmd ผ่าน object orch ที่ส่งเข้ามา
            orch._exec_cmd(f"sudo mv /tmp/sensor_full_upload.py {config.VM_SENSOR_PATH}")
            orch._exec_cmd(f"sudo chown root:root {config.VM_SENSOR_PATH}")
            orch._exec_cmd(f"sudo chmod 755 {config.VM_SENSOR_PATH}")
        except Exception as e:
            print(f"      ⚠️ Failed to update sensor: {e}")
