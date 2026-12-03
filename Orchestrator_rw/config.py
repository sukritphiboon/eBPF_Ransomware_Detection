from pathlib import Path

# =========================================================================
# --- CONFIGURATION (การตั้งค่าระบบ) ---
# =========================================================================
VM_NAME = "RANLAB" 
SNAPSHOT_NAME = "clear_state1"
SSH_HOST = "127.0.0.1"
SSH_PORT = 2222
SSH_USER = "nattatiya"
SSH_PASS = "Huawei@123"
UNZIP_PASS = "infected" 

BASE_DATA_DIR = Path("./dataset_malware_collection").absolute()
VM_SENSOR_PATH = "/home/nattatiya/sensor_full.py"
VM_RW_BASE = "/media/nattatiya/512GB/Ransomware"
VM_WORK_DIR = "/home/nattatiya/work"

# การตั้งค่า Benign Simulator (Mixed Workload)
ENABLE_BENIGN_SIMULATOR = False
VM_BENIGN_SCRIPT = "/home/nattatiya/benign_linux_workload.py" # แก้พาธให้ตรงกับ VM ของคุณ
BENIGN_PROFILE = "Mixed" 

# [SECURITY FIX] ย้าย Log ไปไว้ใน Directory ที่ปลอดภัยและเปลี่ยนนามสกุลเป็น .bin
VM_SENSOR_LOG = "/var/log/sensor_logs/raw_data.bin"
VM_MALWARE_LOG = "/tmp/mw.log"
VM_BENIGN_LOG = "/tmp/benign_sim.log"

DISK_SIZE_GIB = 512
FULL_RUN_DURATION = 600
AUTO_POWER_OFF_VM = True

# [NEW] การตั้งค่า Random Delay เพื่อลด Pattern การตรวจจับ
ENABLE_RANDOM_DELAY = True
RANDOM_DELAY_RANGE = (10, 60) # สุ่มเวลาระหว่าง 10 ถึง 60 วินาที

# [NEW] การตั้งค่าแจ้งเตือน (Notification) - ค่าเริ่มต้น (จะถูก override โดย malware_config.json ถ้ามี)
DISCORD_WEBHOOK_URL = "" 
LINE_NOTIFY_TOKEN = ""    

# [NEW] โหมดดีบัก: ตั้งเป็น True เพื่อแสดงคำสั่ง SSH ทั้งหมดที่รันใน VM
DEBUG_SSH_COMMANDS = False

ACTION_TO_OPCODE = {
    'WRITE': 1, 'READ': 2, 'OPEN': 3, 'RENAME': 5, 
    'MMAP': 6, 'MSYNC': 7, 'EXEC': 8, 'LSEEK': 9, 'UNKNOWN': 0
}