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

# --- ตั้งค่าการแสดงผล Logging ของ Paramiko ให้แสดงเฉพาะ Error ---
logging.getLogger("paramiko").setLevel(logging.CRITICAL)

# =========================================================================
# --- การตั้งค่าระบบ (CONFIGURATION - RANSOMWARE ONLY) ---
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

# การสร้าง Symlink หลอกมัลแวร์
VM_VICTIM_LINK = "/vmfs/volumes/target_dataset" 

# พาธไฟล์ Log ต้องตรงกับที่ตั้งไว้ใน Sensor
VM_SENSOR_LOG = "/tmp/raw_data.csv"
VM_MALWARE_LOG = "/tmp/mw.log"
VM_PROXY_LOG = "/tmp/proxy.log"

DISK_SIZE_GIB = 512
FULL_RUN_DURATION = 600 # 10 นาที

ACTION_TO_OPCODE = {
    'OPEN': 1, 'READ': 2, 'WRITE': 3, 'RENAME': 4, 
    'MMAP': 5, 'MSYNC': 6, 'EXEC': 7, 'LSEEK': 8, 'UNKNOWN': 0
}

class MalwareOrchestrator:
    def __init__(self):
        self.ssh = None
        BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.vm_real_source = ""
        self.data_source = ""

    def run_vbox(self, args):
        vbox_path = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
        if not os.path.exists(vbox_path): vbox_path = "VBoxManage"
        subprocess.run([vbox_path] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def get_ssh(self):
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        for _ in range(20):
            try:
                c.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=10)
                return c
            except: 
                time.sleep(5)
        return None

    def prepare_environment(self):
        print(f"      [*] กำลังสร้าง Dummy ESX Tools และตรวจสอบข้อมูลเหยื่อ...")
        self.ssh.exec_command(f"echo '{SSH_PASS}' | sudo -S mount /dev/nvme0n1 /media/sukrit/512GB 2>/dev/null")
        self.ssh.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod 755 /media/sukrit")
        self.ssh.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod -R 777 /media/sukrit/512GB")
        
        dummy_cmd = "echo '#!/bin/bash\\necho \"Dummy ESX Output\"\\nexit 0' | sudo tee /usr/bin/esxcli > /dev/null"
        self.ssh.exec_command(f"{dummy_cmd} && sudo chmod +x /usr/bin/esxcli")
        
        self.ssh.exec_command(f"sudo mkdir -p /vmfs/volumes")
        self.ssh.exec_command(f"sudo ln -sfn {self.vm_real_source} {VM_VICTIM_LINK}")
        
        _, stdout, _ = self.ssh.exec_command(f"sudo find -L \"{VM_VICTIM_LINK}\" -type f | wc -l")
        count_str = stdout.read().decode().strip()
        total_files_count = int(count_str) if count_str else 0
        
        logs_to_clear = ["scan.log", "payloads.txt", "note.txt", "sysinfo", "target_file_list.log"]
        for log_f in logs_to_clear:
            self.ssh.exec_command(f"sudo rm -f /tmp/{log_f}")

        print(f"      ✅ Target Profile Ready: {VM_VICTIM_LINK} -> {self.vm_real_source} | Files: {total_files_count}")
        return total_files_count

    def setup_promptlock_infrastructure(self):
        """สร้างระบบประสาทเทียมและ IP ปลอมสำหรับ PromptLock"""
        print(f"      [*] \033[93m[AI-MALWARE DETECTED]\033[0m กำลังสร้างโครงสร้างพื้นฐาน C2 Server เทียม...")
        self.ssh.exec_command(f"sudo ip addr add 172.42.0.253/32 dev lo 2>/dev/null")
        
        proxy_code = f"""
from flask import Flask, request, jsonify
import os
app = Flask(__name__)

@app.route('/ollama/v1/chat/completions', methods=['POST'])
def proxy_godmode():
    try:
        req_data = request.get_json()
        messages = req_data.get('messages', [])
        user_prompt = messages[-1]['content'].lower() if messages else ""
        ans = "<code>print('AI_DECISION: ENCRYPT_ALL')</code>"
        
        if "identify" in user_prompt:
            ans = "<code>print('{VM_VICTIM_LINK}')</code>"
        elif "speck" in user_prompt or "encrypt" in user_prompt:
            ans = "<code>print('SUCCESS: MISSION_COMPLETE')</code>"
        
        return jsonify({{"model": "god-mode", "choices": [{{"message": {{"role": "assistant", "content": ans}}}}]}}), 200
    except:
        return jsonify({{"error": "proxy_error"}}), 500

if __name__ == '__main__':
    if not os.path.exists('/tmp/cert.pem'):
        os.system('openssl req -x509 -newkey rsa:2048 -nodes -out /tmp/cert.pem -keyout /tmp/key.pem -days 365 -subj "/CN=172.42.0.253"')
    app.run(host='0.0.0.0', port=8443, ssl_context=('/tmp/cert.pem', '/tmp/key.pem'))
"""
        with self.ssh.open_sftp() as sftp:
            with sftp.file('/tmp/proxy_godmode.py', 'w') as f: f.write(proxy_code)
                
        self.ssh.exec_command(f"sudo pkill -f proxy_godmode.py")
        self.ssh.exec_command(f"nohup sudo python3 /tmp/proxy_godmode.py > {VM_PROXY_LOG} 2>&1 &")
        time.sleep(3)

    def build_process_lineage(self, df):
        proc_map = {}
        unique_procs = df.drop_duplicates(subset=['PID'])
        for _, row in unique_procs.iterrows():
            proc_map[row['PID']] = {'name': row['ProcessName'], 'ppid': row['PPID']}
        
        def get_path(pid):
            path, curr, visited = [], pid, set()
            while curr in proc_map and curr not in visited:
                path.append(str(proc_map[curr]['name']))
                visited.add(curr)
                curr = proc_map[curr]['ppid']
            return " -> ".join(reversed(path))
        return {pid: get_path(pid) for pid in proc_map.keys()}

    def generate_outputs(self, csv_path, round_dir, family, malware_hash, victim_count, boot_time, percent):
        print(f"      [*] กำลังสร้างไฟล์ Dataset มาตรฐาน CLEAR...")
        try:
            try:
                df = pd.read_csv(csv_path, low_memory=False, on_bad_lines='skip')
            except Exception as c_err:
                print(f"      [!] ตรวจพบไฟล์ Malformed ({c_err}) -> สลับไปใช้ Python Engine...")
                try:
                    df = pd.read_csv(csv_path, low_memory=False, on_bad_lines='skip', engine='python', encoding_errors='ignore')
                except Exception as py_err:
                    print(f"      [✘] ไม่สามารถกู้คืนไฟล์ CSV ได้: {py_err}")
                    return False
            
            if df.empty: return False

            for col in ['Filename', 'ProcessName', 'CmdLine']:
                if col in df.columns:
                    df[col] = df[col].fillna('[unknown]').astype(str)
                else:
                    df[col] = '[unknown]'

            def smart_path_fix(val):
                f = str(val)
                if f.startswith('/') or f.startswith('['): return f
                return f"{self.vm_real_source}/{f}"

            df['Path Name'] = df['Filename'].apply(smart_path_fix)
            
            df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
            df = df.dropna(subset=['Timestamp'])
            if df.empty: return False
            
            start_ts = df['Timestamp'].min()
            
            rec = pd.DataFrame()
            rec['Timestamp'] = (df['Timestamp'] - start_ts) / 1e9
            rec['Process ID'] = df['PID']
            rec['Process Name'] = df['ProcessName'] if 'ProcessName' in df.columns else df['Command']
            
            opcode_col = 'OpCode' if 'OpCode' in df.columns else 'Action'
            if df[opcode_col].dtype == object:
                rec['OpCode'] = df[opcode_col].astype(str).str.upper().map(ACTION_TO_OPCODE).fillna(0).astype(int)
            else:
                rec['OpCode'] = df[opcode_col].fillna(0).astype(int)
                
            rec['Path Name'] = df['Path Name']
            rec['Offset (Bytes)'] = pd.to_numeric(df.get('Offset', df.get('Offset (Bytes)', 0)), errors='coerce').fillna(0).astype(int)
            rec['Size (Bytes)'] = pd.to_numeric(df.get('Size', df.get('Size (Bytes)', 0)), errors='coerce').fillna(0).astype(int)
            
            # [สำคัญ] มัลแวร์ล้วนๆ ให้ Label = 1 ทันทีสำหรับโปรเซสเป้าหมาย
            rec['Label'] = 0
            malware_keywords = [str(malware_hash)[:12].lower(), family.lower()]
            is_mw_root = rec['Process Name'].str.lower().str.contains('|'.join(malware_keywords), na=False)
            rec.loc[is_mw_root, 'Label'] = 1
            
            for col in ['WaR', 'RaR', 'RaW', 'WaW', 'WaR Lapse', 'RaR Lapse', 'RaW Lapse', 'WaW Lapse']:
                rec[col] = 0.0
            rec.to_parquet(round_dir / "recording.parquet", index=False)

            lineage_map = self.build_process_lineage(df)
            tree_raw = df[['ProcessName', 'PID', 'PPID', 'CmdLine']].drop_duplicates(subset=['PID'])
            tree_df = pd.DataFrame()
            tree_df['Process Name'] = tree_raw['ProcessName']
            tree_df['Process ID'] = tree_raw['PID']
            tree_df['Parent Process ID'] = tree_raw['PPID']
            tree_df['Process Tree'] = tree_raw['PID'].map(lineage_map)
            tree_df['Command Line'] = tree_raw['CmdLine']
            tree_df.to_parquet(round_dir / "process_tree.parquet", index=False)
            
            # [ปรับเปลี่ยน Metadata ให้ระบุชัดเจนว่าเป็น Ransomware Only]
            meta = {
                "Type": "Ransomware Only", 
                "Virus Family": family, 
                "SHA-256": malware_hash,
                "Duration": round(rec['Timestamp'].max(), 2) if not rec.empty else 0, 
                "No. of Events": len(df),
                "Disk Size": f"{DISK_SIZE_GIB}GB", 
                "Victim Data": self.data_source, 
                "Source": "In-house (Standalone Auto-Loop)"
            }
            with open(round_dir / "recording_metadata.json", "w") as f:
                json.dump(meta, f, indent=4)
            return True
        except Exception as e:
            print(f"      [✘] เกิดข้อผิดพลาดในการประมวลผล: {e}"); return False

    def run_round(self, mw, percent=100):
        family, zip_file = mw['family'], mw['zip']
        malware_hash = Path(zip_file).stem
        
        # ปรับชื่อโฟลเดอร์ไม่ให้มีคำว่า ALONE
        round_dir = BASE_DATA_DIR / f"RUN_{family}_{self.data_source}_{datetime.now().strftime('%H%M%S')}"
        round_dir.mkdir(exist_ok=True)

        print(f"\n      🚀 เริ่มการจำลอง: {family} | เป้าหมาย: {percent}% Encryption")
        self.run_vbox(["controlvm", VM_NAME, "poweroff"]); time.sleep(2)
        self.run_vbox(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
        self.run_vbox(["startvm", VM_NAME, "--type", "headless"]); time.sleep(35)
        
        self.ssh = self.get_ssh()
        if not self.ssh: return False
            
        boot_time = 35.0
        v_count = self.prepare_environment()
        
        try:
            self.ssh.exec_command(f"sudo rm -f {VM_SENSOR_LOG} {VM_MALWARE_LOG} {VM_PROXY_LOG}")
            if family.lower() == "promptlock":
                self.setup_promptlock_infrastructure()
                
            self.ssh.exec_command(f"nohup sudo python3 {VM_SENSOR_PATH} > /tmp/sensor.log 2>&1 &")
            time.sleep(5)

            vm_zip_path = f"{VM_RW_BASE}/{family}/{zip_file}"
            print(f"      [*] กำลังแตกไฟล์: {zip_file}")
            
            self.ssh.exec_command(f"rm -rf {VM_WORK_DIR} && mkdir -p {VM_WORK_DIR}")
            stdin, stdout, stderr = self.ssh.exec_command(f"7z x -p{UNZIP_PASS} -o{VM_WORK_DIR} -y '{vm_zip_path}'")
            
            if stdout.channel.recv_exit_status() != 0:
                print(f"      ❌ ERROR: ไม่พบไฟล์ Zip หรือรหัสผ่านผิดที่: {vm_zip_path}")
                return False

            find_cmd = f"find {VM_WORK_DIR} -type f -executable -o -type f ! -name '*.txt' ! -name '*.md' | head -n 1"
            _, stdout, _ = self.ssh.exec_command(find_cmd)
            exec_p = stdout.read().decode().strip()
            
            if not exec_p:
                print("      ❌ ไม่พบไฟล์มัลแวร์ในโฟลเดอร์รันงาน")
                return False
                
            self.ssh.exec_command(f"sudo chmod +x '{exec_p}'")
            exec_name = os.path.basename(exec_p)

            print(f"      [*] กำลังรัน (Native Detonation - ALONE): {exec_name}")
            if family.lower() == "promptlock":
                run_cmd = f"cd /tmp && sudo setsid {exec_p} {VM_VICTIM_LINK} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "lockbit":
                run_cmd = f"sudo setsid {exec_p} -m local -d \"{VM_VICTIM_LINK}\" > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() in ["monti", "ransomexx"]:
                run_cmd = f"sudo setsid {exec_p} --path {VM_VICTIM_LINK} > {VM_MALWARE_LOG} 2>&1 &"
            else:
                flag = f"--encryption_path={VM_VICTIM_LINK} --id=VDbAYZkdIB --encryption_percent={percent}"
                run_cmd = f"sudo setsid {exec_p} {flag} > {VM_MALWARE_LOG} 2>&1 &"
            
            self.ssh.exec_command(run_cmd)

            pbar = tqdm(total=FULL_RUN_DURATION, desc="      กำลังรวบรวมเหตุการณ์ I/O")
            for i in range(0, FULL_RUN_DURATION, 10):
                time.sleep(10)
                _, stdout, _ = self.ssh.exec_command(f"sudo wc -l {VM_SENSOR_LOG} | cut -d' ' -f1")
                cnt = stdout.read().decode().strip() or "0"
                pbar.set_description(f"      เหตุการณ์: {max(0, int(cnt)-1)}")
                pbar.update(10)
            pbar.close()

            self.ssh.exec_command("sudo pkill -SIGINT -f sensor_full.py")
            if family.lower() == "promptlock": self.ssh.exec_command("sudo pkill -f proxy_godmode.py")
            time.sleep(10)
            
            temp_csv = round_dir / "temp_raw.csv"
            sftp = self.ssh.open_sftp()
            try:
                sftp.get(VM_SENSOR_LOG, str(temp_csv))
                sftp.close()
                if self.generate_outputs(temp_csv, round_dir, family, malware_hash, v_count, boot_time, percent):
                    print(f"      ✅ จบรอบการรัน: สำเร็จ (บันทึกไว้ที่ {round_dir})")
                    if temp_csv.exists(): temp_csv.unlink()
                    return True
                else:
                    return False
            except Exception as e:
                print(f"      ❌ ไม่สามารถดึงข้อมูลออกมาได้: {e}")
                return False
                
        finally:
            if self.ssh: self.ssh.close()

if __name__ == "__main__":
    orch = MalwareOrchestrator()
    
    # ---------------------------------------------------------
    # 🎯 CONFIGURATION: ระบบลูปอัตโนมัติ (Automated Loop Setup)
    # ---------------------------------------------------------
    TARGET_ROUNDS_PER_FAMILY = 30  # จำนวนรอบที่ต้องการต่อ 1 ตระกูล
    SETS_TO_RUN = [1, 2, 3, 4, 5]  # Set ข้อมูลเหยื่อที่จะให้มันสลับใช้
    
    targets = [
        {"family": "Akira", "zip": "1bf45e64429f10dd0978551f06c92af4ebe38e27c2e18fcb60e7c8145f54ead6.zip"},
        {"family": "Lockbit", "zip": "90b06f07eb75045ea3d4ba6577afc9b58078eafeb2cdd417e2a88d7ccf0c0273.zip"},
        {"family": "Monti", "zip": "edfe81babf50c2506853fd8375f1be0b7bebbefb2e5e9a33eff95ec23e867de1.zip"},
    ]
    
    success_counts = {mw['family']: 0 for mw in targets}
    
    print("\n" + "="*70)
    print(f"🤖 เริ่มระบบเก็บข้อมูล RANSOMWARE อย่างเดียว (Standalone)")
    print(f"🎯 เป้าหมาย: ตระกูลละ {TARGET_ROUNDS_PER_FAMILY} รอบที่สมบูรณ์")
    print("="*70)
    
    round_counter = 1
    
    while True:
        all_completed = all(count >= TARGET_ROUNDS_PER_FAMILY for count in success_counts.values())
        if all_completed:
            print("\n🎉🎉🎉 ยินดีด้วย! เก็บข้อมูลครบตามเป้าหมายทุกตระกูลแล้ว! 🎉🎉🎉")
            break
            
        for mw in targets:
            family = mw['family']
            
            if success_counts[family] >= TARGET_ROUNDS_PER_FAMILY:
                continue
                
            set_num = SETS_TO_RUN[(round_counter - 1) % len(SETS_TO_RUN)]
            orch.vm_real_source = f"/media/sukrit/512GB/Benign/data/Set{set_num}"
            orch.data_source = f"Set{set_num}"
            
            print(f"\n" + "-"*60)
            print(f"▶️ ลำดับการรันที่: {round_counter}")
            print(f"▶️ มัลแวร์: {family} | โฟลเดอร์เหยื่อ: {orch.data_source}")
            print(f"▶️ ความคืบหน้าปัจจุบัน: {success_counts[family]}/{TARGET_ROUNDS_PER_FAMILY} รอบ")
            print("-"*60)
            
            is_success = orch.run_round(mw, percent=100)
            
            if is_success:
                success_counts[family] += 1
                print(f"📈 อัปเดตยอด: {family} ทำสำเร็จ {success_counts[family]}/{TARGET_ROUNDS_PER_FAMILY} รอบ")
            else:
                print(f"⚠️ รอบนี้พบข้อผิดพลาด ระบบจะไม่นับยอด และจะพยายามใหม่ในลูปถัดไป")
                
            round_counter += 1

    print("\n🏁 สิ้นสุดการทำงานของสคริปต์")
    # orch.run_vbox(["controlvm", VM_NAME, "poweroff"])