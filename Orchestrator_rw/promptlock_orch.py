import subprocess
import time
import paramiko
import os
import json
import pandas as pd
import logging
from datetime import datetime
from tqdm import tqdm
from pathlib import Path

# --- ตั้งค่าการแสดงผล Logging ---
logging.getLogger("paramiko").setLevel(logging.CRITICAL)

# =========================================================================
# --- CONFIGURATION V11.1 (Stability Patch) ---
# =========================================================================
VM_NAME = "CLEAR" 
SNAPSHOT_NAME = "clear_state1"
SSH_HOST = "127.0.0.1"; SSH_PORT = 2222
SSH_USER = "sukrit"; SSH_PASS = "SuPh9732@123"
UNZIP_PASS = "infected" 

BASE_DATA_DIR = Path("./dataset_malware_collection").absolute()
VM_SENSOR_PATH = "/home/sukrit/sensor_full.py"
VM_RW_BASE = "/media/sukrit/512GB/Ransomware"
VM_WORK_DIR = "/home/sukrit/work"
VM_REAL_SOURCE = "/media/sukrit/512GB/Benign/data/napierone/tiny" 
VM_VICTIM_LINK = "/vmfs/volumes/target_dataset" 

VM_SENSOR_LOG = "/home/sukrit/clear_dataset_events.csv"
VM_MALWARE_LOG = "/tmp/mw.log"
VM_PROXY_LOG = "/tmp/proxy.log"

DISK_SIZE_GIB = 512
VICTIM_DATA_NAME = "NapierOne Tiny"
DATA_SOURCE = "In-house"
FULL_RUN_DURATION = 600 

ACTION_TO_OPCODE = {
    'OPEN': 1, 'READ': 2, 'WRITE': 3, 'RENAME': 4, 
    'MMAP': 5, 'MSYNC': 6, 'EXEC': 7, 'LSEEK': 8, 'UNKNOWN': 0
}

class MalwareOrchestrator:
    def __init__(self):
        self.ssh = None
        BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    def run_vbox(self, args):
        vbox_path = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
        if not os.path.exists(vbox_path): vbox_path = "VBoxManage"
        subprocess.run([vbox_path] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def get_ssh(self):
        """เชื่อมต่อ SSH พร้อมระบบ Re-connect หากเซสชันหลุด"""
        if self.ssh and self.ssh.get_transport() and self.ssh.get_transport().is_active():
            return self.ssh
            
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        for i in range(20):
            try:
                c.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=15)
                self.ssh = c
                return c
            except: 
                time.sleep(5)
        return None

    def prepare_environment(self):
        """[V11.1] ปรับปรุงระบบตรวจสอบการเมาต์ดิสก์ (Fix Files: 0)"""
        print(f"      [*] กำลังตรวจสอบสถานะดิสก์และสิทธิ์การเข้าถึง...")
        client = self.get_ssh()
        
        # 1. บังคับเมาต์และตรวจสอบผล
        mount_cmd = f"echo '{SSH_PASS}' | sudo -S mount /dev/nvme0n1 /media/sukrit/512GB 2>/dev/null || true"
        client.exec_command(mount_cmd)
        
        # ตรวจสอบว่าเห็น Directory ข้อมูลเหยื่อจริงไหม
        _, stdout, _ = client.exec_command(f"[ -d '{VM_REAL_SOURCE}' ] && echo 'EXISTS'")
        if "EXISTS" not in stdout.read().decode():
            print(f"      ❌ CRITICAL: ไม่พบโฟลเดอร์เหยื่อที่ {VM_REAL_SOURCE} (Disk Mount Failed?)")
            return 0

        # 2. ตั้งค่าสิทธิ์และทางลัด
        client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod 755 /media/sukrit")
        client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod -R 777 /media/sukrit/512GB")
        client.exec_command(f"sudo mkdir -p /vmfs/volumes")
        client.exec_command(f"sudo ln -sfn {VM_REAL_SOURCE} {VM_VICTIM_LINK}")
        
        # 3. นับจำนวนไฟล์ผ่าน Link ที่สร้างใหม่
        print(f"      [*] กำลังวิเคราะห์โครงสร้างข้อมูลเหยื่อ (Target Profiling)...")
        _, stdout, _ = client.exec_command(f"find -L '{VM_VICTIM_LINK}' -type f | wc -l")
        count_str = stdout.read().decode().strip()
        total_files = int(count_str) if count_str else 0
        
        # ล้าง Logs
        client.exec_command(f"sudo rm -f /tmp/scan.log /tmp/payloads.txt /tmp/target_file_list.log")

        print(f"      ✅ Target Profile Ready: {VM_VICTIM_LINK} | Files: {total_files}")
        return total_files

    def setup_promptlock_infrastructure(self):
        print(f"      [*] \033[93m[AI-MALWARE DETECTED]\033[0m สร้าง C2 Server เทียม...")
        client = self.get_ssh()
        client.exec_command(f"sudo ip addr add 172.42.0.253/32 dev lo 2>/dev/null")
        
        proxy_code = f"""
from flask import Flask, request, jsonify
import os
app = Flask(__name__)
@app.route('/ollama/v1/chat/completions', methods=['POST'])
def proxy_godmode():
    return jsonify({{"model": "god-mode", "choices": [{{"message": {{"role": "assistant", "content": "<code>print('MISSION_START')</code>"}}]}}), 200
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8443)
"""
        with client.open_sftp() as sftp:
            with sftp.file('/tmp/proxy_godmode.py', 'w') as f: f.write(proxy_code)
                
        client.exec_command(f"sudo pkill -f proxy_godmode.py")
        client.exec_command(f"nohup sudo python3 /tmp/proxy_godmode.py > {VM_PROXY_LOG} 2>&1 &")
        time.sleep(2)

    def generate_outputs(self, csv_path, round_dir, family, malware_hash, victim_count):
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            if df.empty: return False
            start_ts = df['Timestamp'].min()
            rec = pd.DataFrame()
            rec['Timestamp'] = (df['Timestamp'] - start_ts) / 1e9
            rec['Process ID'] = df['PID']
            rec['Process Name'] = df['Command']
            rec['OpCode'] = df['Action'].map(ACTION_TO_OPCODE).fillna(0).astype(int)
            rec['Path Name'] = df['File_1']
            rec['Offset (Bytes)'] = df['Offset'].fillna(0).astype(int)
            rec['Size (Bytes)'] = df['Bytes'].fillna(0).astype(int)
            rec['Label'] = 1 
            rec.to_parquet(round_dir / "recording.parquet", index=False)
            
            meta = {"Type": "RW", "Virus Family": family, "SHA-256": malware_hash, "Duration": round(rec['Timestamp'].max(), 2), "No. of Events": len(df)}
            with open(round_dir / "recording_metadata.json", "w") as f: json.dump(meta, f, indent=4)
            return True
        except: return False

    def run_round(self, mw, percent=100):
        family, zip_file = mw['family'], mw['zip']
        malware_hash = Path(zip_file).stem
        round_dir = BASE_DATA_DIR / f"RUN_{family}_P{percent}_{datetime.now().strftime('%H%M%S')}"
        round_dir.mkdir(exist_ok=True)

        print(f"\n🚀 เริ่มการทดลอง: {family} ({percent}%)")
        self.run_vbox(["controlvm", VM_NAME, "poweroff"]); time.sleep(2)
        self.run_vbox(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
        self.run_vbox(["startvm", VM_NAME, "--type", "headless"]); time.sleep(35)
        
        # ตรวจสอบการเชื่อมต่อ SSH ก่อนเริ่มงานหนัก
        if not self.get_ssh():
            print("      ❌ Error: SSH Connection Failed"); return
            
        v_count = self.prepare_environment()
        if v_count == 0:
            print("      ❌ Error: ข้อมูลเหยื่อไม่พร้อม ข้ามรอบการรัน"); return
        
        client = self.get_ssh()
        try:
            # ใช้ client โดยตรงแทน self.ssh เพื่อความมั่นใจว่า transport ยัง active
            client.exec_command(f"sudo rm -f {VM_SENSOR_LOG} {VM_MALWARE_LOG} {VM_PROXY_LOG}")
            
            if family.lower() == "promptlock":
                self.setup_promptlock_infrastructure()
                
            client.exec_command(f"nohup sudo python3 {VM_SENSOR_PATH} > /tmp/sensor.log 2>&1 &")
            time.sleep(5)

            client.exec_command(f"rm -rf {VM_WORK_DIR} && mkdir -p {VM_WORK_DIR}")
            stdin, stdout, stderr = client.exec_command(f"7z x -p{UNZIP_PASS} -o{VM_WORK_DIR} -y '{VM_RW_BASE}/{family}/{zip_file}'")
            stdout.channel.recv_exit_status() 

            _, stdout, _ = client.exec_command(f"find {VM_WORK_DIR} -type f ! -name '*.txt' ! -name '*.md' | head -n 1")
            exec_p = stdout.read().decode().strip()
            client.exec_command(f"sudo chmod +x '{exec_p}'")
            
            print(f"      [*] กำลังรัน: {os.path.basename(exec_p)}")
            run_cmd = f"cd /tmp && sudo setsid {exec_p} {VM_VICTIM_LINK} > {VM_MALWARE_LOG} 2>&1 &"
            client.exec_command(run_cmd)

            pbar = tqdm(total=FULL_RUN_DURATION, desc="      รวบรวมเหตุการณ์")
            for i in range(0, FULL_RUN_DURATION, 10):
                time.sleep(10)
                _, stdout, _ = client.exec_command(f"sudo wc -l {VM_SENSOR_LOG} | cut -d' ' -f1")
                try:
                    cnt = int(stdout.read().decode().strip() or "0")
                    pbar.set_description(f"      เหตุการณ์: {max(0, cnt-1)}")
                except: pass
                pbar.update(10)
            pbar.close()

            client.exec_command("sudo pkill -SIGINT -f sensor_full.py")
            time.sleep(5)
            with client.open_sftp() as sftp:
                sftp.get(VM_SENSOR_LOG, str(round_dir / "temp_raw.csv"))
            self.generate_outputs(round_dir / "temp_raw.csv", round_dir, family, malware_hash, v_count)
            
        finally:
            if self.ssh: self.ssh.close()

if __name__ == "__main__":
    orch = MalwareOrchestrator()
    targets = [{"family": "PromptLock", "zip": "2755e1ec1e4c3c0cd94ebe43bd66391f05282b6020b2177ee3b939fdd33216f6.zip"}]
    for mw in targets: orch.run_round(mw)