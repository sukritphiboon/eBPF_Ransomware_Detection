import subprocess
import time
import paramiko
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from tqdm import tqdm
from pathlib import Path
import logging

# --- ตั้งค่าการแสดงผล Logging ---
logging.getLogger("paramiko").setLevel(logging.CRITICAL)

# =========================================================================
# --- CONFIGURATION V16.3 (Mixed Workload & 100% Path Accuracy) ---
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

# [NEW] การตั้งค่า Benign Simulator
ENABLE_BENIGN_SIMULATOR = False 
VM_BENIGN_SCRIPT = "/home/sukrit/benign_linux_workload.py"
BENIGN_PROFILE = "Mixed" # เลือก Profile: Mixed, 7z, install, etc.

VM_SENSOR_LOG = "/tmp/raw_data.csv"
VM_MALWARE_LOG = "/tmp/mw.log"
VM_BENIGN_LOG = "/tmp/benign_sim.log"
VM_BIOSNOOP_LOG = "/tmp/biosnoop.log"

DISK_SIZE_GIB = 512
FULL_RUN_DURATION = 100 

AUTO_POWER_OFF_VM = True 

ACTION_TO_OPCODE = {
    'WRITE': 1, 'READ': 2, 'OPEN': 3, 'RENAME': 5, 
    'MMAP': 6, 'MSYNC': 7, 'EXEC': 8, 'LSEEK': 9, 'UNKNOWN': 0
}

class MalwareOrchestrator:
    def __init__(self):
        self.ssh = None
        BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.vm_real_source = ""
        self.data_source = ""

    def build_process_lineage(self, df, proc_col):
        proc_map = {}
        unique_procs = df.drop_duplicates(subset=['PID'])
        for _, row in unique_procs.iterrows():
            ppid = row['PPID'] if 'PPID' in df.columns else 0
            proc_map[row['PID']] = {'name': row[proc_col], 'ppid': ppid}
        
        def get_path(pid):
            path, curr, visited = [], pid, set()
            while curr in proc_map and curr not in visited:
                path.append(str(proc_map[curr]['name']))
                visited.add(curr)
                curr = proc_map[curr]['ppid']
            return " -> ".join(reversed(path))
        return {pid: get_path(pid) for pid in proc_map.keys()}

    def run_vbox(self, args):
        vbox_path = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
        if not os.path.exists(vbox_path): vbox_path = "VBoxManage"
        subprocess.run([vbox_path] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def get_ssh(self):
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
        print(f"      [*] กำลังตรวจสอบสถานะดิสก์และสิทธิ์การเข้าถึง...")
        client = self.get_ssh()
        
        mount_cmd = f"echo '{SSH_PASS}' | sudo -S mount /dev/nvme0n1 /media/sukrit/512GB 2>/dev/null || true"
        _, stdout_mnt, _ = client.exec_command(mount_cmd)
        stdout_mnt.channel.recv_exit_status()
        
        _, stdout_chk, _ = client.exec_command(f"[ -d '{self.vm_real_source}' ] && echo 'EXISTS'")
        if "EXISTS" not in stdout_chk.read().decode():
            print(f"      ❌ CRITICAL: ไม่พบโฟลเดอร์เหยื่อที่ {self.vm_real_source}")
            return 0

        _, out1, _ = client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod 755 /media/sukrit")
        out1.channel.recv_exit_status()
        
        client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod 755 /media/sukrit/512GB")
        _, out2, _ = client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod -R 777 '{self.vm_real_source}'")
        out2.channel.recv_exit_status()
        
        print(f"      [*] กำลังนับจำนวนไฟล์เป้าหมาย (ไม่ต้องสแกนสร้าง Map)...")
        count_cmd = f"find -L '{self.vm_real_source}' -type f 2>/dev/null | wc -l"
        _, stdout_wc, _ = client.exec_command(count_cmd)
        count_str = stdout_wc.read().decode().strip()
        
        try: total_files = int(count_str)
        except ValueError: total_files = 0
        
        client.exec_command(f"sudo rm -f /tmp/scan.log /tmp/payloads.txt")
        print(f"      ✅ Target Profile Ready: {self.vm_real_source} | Files: {total_files:,}")
        return total_files

    def generate_outputs(self, csv_path, round_dir, family, malware_hash, victim_count):
        try:
            # [FIXED] ข้ามบรรทัด Error ที่เกิดจากลูกน้ำในชื่อไฟล์ (IceFire issue)
            df = pd.read_csv(csv_path, low_memory=False, on_bad_lines='skip')
            if df.empty: return False
            
            proc_col = 'ProcessName' if 'ProcessName' in df.columns else 'Command'
            path_col = 'Path' if 'Path' in df.columns else ('Filename' if 'Filename' in df.columns else 'File_1')
            size_col = 'Size' if 'Size' in df.columns else 'Bytes'
            opcode_col = 'OpCode' if 'OpCode' in df.columns else 'Action'

            # --- [HOTFIX] บังคับแปลงคอลัมน์ตัวเลขให้เป็น Numeric ป้องกันปัญหา String Subtraction ---
            df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
            df['PID'] = pd.to_numeric(df['PID'], errors='coerce')
            df[size_col] = pd.to_numeric(df[size_col], errors='coerce')
            if 'Offset' in df.columns:
                df['Offset'] = pd.to_numeric(df['Offset'], errors='coerce')
            
            # ลบบรรทัดที่เป็น NaN (บรรทัดข้อมูลขยะหรือ Header ที่แทรกกลางไฟล์) ทิ้ง
            df = df.dropna(subset=['Timestamp', 'PID']).copy()
            if df.empty: return False
            
            start_ts = df['Timestamp'].min()

            print(f"      [*] กำลังสร้าง Process Tree...")
            lineage_map = self.build_process_lineage(df, proc_col)
            tree_raw = df.drop_duplicates(subset=['PID']).copy()
            tree_df = pd.DataFrame()
            tree_df['Process Name'] = tree_raw[proc_col].fillna('[unknown]').astype(str)
            tree_df['Process ID'] = tree_raw['PID']
            tree_df['Parent Process ID'] = tree_raw['PPID'] if 'PPID' in tree_raw.columns else 0
            tree_df['Process Tree'] = tree_raw['PID'].map(lineage_map)
            tree_df['Command Line'] = tree_raw['CmdLine'] if 'CmdLine' in tree_raw.columns else '[unknown]'
            tree_df.to_parquet(round_dir / "process_tree.parquet", index=False)

            print(f"      [*] กำลังแปลงข้อมูลเป็น Parquet (ความแม่นยำพาธ 100%)...")
            rec = pd.DataFrame()
            rec['Timestamp'] = (df['Timestamp'] - start_ts) / 1e9
            rec['Process ID'] = df['PID']
            rec['Process Name'] = df[proc_col].fillna('[unknown]').astype(str)
            
            if df[opcode_col].dtype == object:
                rec['OpCode'] = df[opcode_col].astype(str).str.upper().map(ACTION_TO_OPCODE).fillna(0).astype(int)
            else:
                rec['OpCode'] = df[opcode_col].fillna(0).astype(int)
                
            # --- [FIXED] ระบบประกอบร่างพาธอัตโนมัติ (Fallback) สำหรับ Sensor รุ่นเก่า ---
            def ensure_full_path(val):
                p = str(val).strip()
                if p.startswith('['): return p # ปล่อย [unknown] ผ่านไป
                
                # 1. แก้บั๊ก eBPF ตัด Root Mount Point ทิ้งตอน Rename
                if p.startswith('/Benign'):
                    return f"/media/sukrit/512GB{p}"
                    
                # 2. แก้บั๊ก Symlink (ถ้ามีรันโหมด Standalone หลงมา)
                if p.startswith('/vmfs/volumes/target_dataset'):
                    return p.replace('/vmfs/volumes/target_dataset', self.vm_real_source)
                    
                # 3. ถ้าเป็นชื่อไฟล์สั้นๆ หรือไม่มี / นำหน้า ให้แปะ Full Path ให้
                if not p.startswith('/'):
                    base = self.vm_real_source.rstrip('/')
                    return f"{base}/{p}"
                    
                return p

            rec['Path Name'] = df[path_col].fillna('[unknown]').apply(ensure_full_path)
            # ----------------------------------------------------------------------
            
            rec['Offset (Bytes)'] = df['Offset'].fillna(0).astype(int) if 'Offset' in df.columns else 0
            rec['Size (Bytes)'] = df[size_col].fillna(0).astype(int)
            
            for col in ['WaR', 'RaR', 'RaW', 'WaW', 'WaR Lapse', 'RaR Lapse', 'RaW Lapse', 'WaW Lapse']:
                rec[col] = 0.0

            # หา Label 1 (Malware)
            malware_keywords = [str(malware_hash)[:12].lower(), family.lower()]
            is_mw_root = rec['Process Name'].str.lower().str.contains('|'.join(malware_keywords), na=False)
            mw_pids = set(rec[is_mw_root]['Process ID'].unique())
            
            pids_added = True
            while pids_added:
                pids_added = False
                parent_pids = df['PPID'] if 'PPID' in df.columns else pd.Series(dtype=int)
                if not parent_pids.empty:
                    children = df[parent_pids.isin(mw_pids)]['PID'].unique()
                    for child in children:
                        if child not in mw_pids:
                            mw_pids.add(child)
                            pids_added = True
                            
            rec['Label'] = 0
            rec.loc[rec['Process ID'].isin(mw_pids), 'Label'] = 1

            rec.to_parquet(round_dir / "recording.parquet", index=False)
            
            csv_path_obj = Path(csv_path)
            if csv_path_obj.exists(): csv_path_obj.unlink()
            
            total_malware = (rec['Label'] == 1).sum()
            total_benign = len(rec) - total_malware
            
            clean_size = df[size_col].fillna(0).astype(int)
            r_bytes = clean_size[rec['OpCode'] == 2].sum()
            w_bytes = clean_size[rec['OpCode'] == 1].sum()

            meta = {
                "Type": "Mixed Workload" if ENABLE_BENIGN_SIMULATOR else "RW", 
                "Virus Family": family, 
                "SHA-256": malware_hash, 
                "Benign Tasks": f"{BENIGN_PROFILE} Profile" if ENABLE_BENIGN_SIMULATOR else "None",
                "Duration": round(rec['Timestamp'].max(), 2), 
                "No. of Commands": len(df),
                "Read Traffic": round(r_bytes / (1024**2), 2),
                "Write Traffic": round(w_bytes / (1024**2), 2),
                "Disk Size": f"{DISK_SIZE_GIB}GB",
                "Victim Data": self.data_source,
                "Source": f"In-house (V16.3 Mixed Mode - {self.data_source})",
                "OS": "Linux (Ubuntu)",
                "Malware Events (Label 1)": int(total_malware),
                "Benign/System Events (Label 0)": int(total_benign)
            }
            with open(round_dir / "recording_metadata.json", "w") as f: 
                json.dump(meta, f, indent=4)
                
            print(f"      ✅ Labeling สรุป: พบมัลแวร์ {total_malware:,} เหตุการณ์ | Benign/Noise {total_benign:,} เหตุการณ์")
            return True
            
        except Exception as e: 
            print(f"      [✘] เกิดข้อผิดพลาดในการสร้าง Output: {e}")
            return False

    def run_round(self, mw, percent=100):
        family, zip_file = mw['family'], mw['zip']
        malware_hash = Path(zip_file).stem
        
        round_dir = BASE_DATA_DIR / f"RUN_MIXED_{family}_{self.data_source}_{datetime.now().strftime('%H%M%S')}"

        print(f"\n🚀 เริ่มการทดลอง: {family} ({percent}%) -> Target: {self.data_source}")
        
        max_boot_retries = 3
        ssh_connected = False
        
        for attempt in range(max_boot_retries):
            if attempt > 0: print(f"      ⚠️ กำลังบังคับรีบูต VM ใหม่ (ความพยายาม {attempt + 1}/{max_boot_retries})...")
            if self.ssh:
                try: self.ssh.close()
                except: pass
                self.ssh = None

            self.run_vbox(["controlvm", VM_NAME, "poweroff"]); time.sleep(3)
            self.run_vbox(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
            self.run_vbox(["startvm", VM_NAME, "--type", "headless"]); time.sleep(25)
            
            if self.get_ssh(): ssh_connected = True; break
        
        if not ssh_connected:
            print(f"      ❌ CRITICAL: VM บูตไม่ขึ้นข้ามการทดสอบเซ็ตนี้"); return
        
        v_count = self.prepare_environment()
        if v_count == 0: return
        
        client = self.get_ssh()

        try:
            client.exec_command(f"sudo rm -f {VM_SENSOR_LOG} {VM_MALWARE_LOG} {VM_BENIGN_LOG} {VM_BIOSNOOP_LOG}")
            client.exec_command(f"nohup sudo python3 {VM_SENSOR_PATH} > /tmp/sensor.log 2>&1 &")
            
            print(f"      [*] กำลังเริ่มต้น Block-Layer Sensor (biosnoop)...")
            find_bs = "if [ -x /usr/sbin/biosnoop-bpfcc ]; then echo '/usr/sbin/biosnoop-bpfcc'; elif [ -x /usr/sbin/biosnoop ]; then echo '/usr/sbin/biosnoop'; else echo 'NOT_FOUND'; fi"
            _, stdout_bs, _ = client.exec_command(find_bs)
            bs_path = stdout_bs.read().decode().strip()
            if bs_path != "NOT_FOUND":
                client.exec_command(f"sudo bash -c 'PYTHONUNBUFFERED=1 stdbuf -oL nohup {bs_path} > {VM_BIOSNOOP_LOG} 2>/dev/null &'")
            time.sleep(5)

            client.exec_command(f"rm -rf {VM_WORK_DIR} && mkdir -p {VM_WORK_DIR}")
            zip_target_path = f"{VM_RW_BASE}/{family}/{zip_file}"
            
            # [FIXED] รับค่าออกมาเป็น tuple ก่อนค่อยเรียก .channel.recv_exit_status()
            _, stdout_7z, _ = client.exec_command(f"7z x -p{UNZIP_PASS} -o{VM_WORK_DIR} -y '{zip_target_path}'")
            stdout_7z.channel.recv_exit_status() 

            _, stdout, _ = client.exec_command(f"find {VM_WORK_DIR} -type f ! -name '*.txt' ! -name '*.md' | head -n 1")
            exec_p = stdout.read().decode().strip()
            if not exec_p: print(f"      ❌ Error: หาไฟล์มัลแวร์ไม่พบ"); return 
            
            exec_name = os.path.basename(exec_p)
            
            # [FIXED] รับค่าออกมาเป็น tuple ก่อนค่อยเรียก .channel.recv_exit_status()
            _, stdout_chmod, _ = client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod +x '{exec_p}'")
            stdout_chmod.channel.recv_exit_status()
            
            # =================================================================
            # [NEW] เริ่มต้น Benign Simulator ล่วงหน้า 2 วินาที ก่อนปล่อยมัลแวร์
            # =================================================================
            if ENABLE_BENIGN_SIMULATOR:
                set_num = self.data_source.replace("Set", "")
                print(f"      [*] กำลังรัน: Benign Simulator (Profile: {BENIGN_PROFILE})")
                
                # สั่งรันสคริปต์ใน Background โดยส่ง Parameter ให้ตรงกับ Set ปัจจุบัน
                benign_cmd = (f"nohup sudo python3 {VM_BENIGN_SCRIPT} "
                              f"--set {set_num} --profile {BENIGN_PROFILE} "
                              f"--data-root {self.vm_real_source} "
                              f"--duration {FULL_RUN_DURATION} > {VM_BENIGN_LOG} 2>&1 &")
                client.exec_command(benign_cmd)
                time.sleep(2) # ให้เวลา Benign รันเปิดเบราว์เซอร์หรือออฟฟิศก่อน

            # เริ่มต้น Malware
            print(f"      [*] กำลังรัน: Malware ({exec_name})")
            if family.lower() == "blackbasta":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "hellokitty":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} -v -d {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "ransomexx":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "icefire":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "sodinokibi" or family.lower() == "monti" :
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} --path {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            else:
                flag = f"--encryption_path={self.vm_real_source} --id=VDbAYZkdIB --encryption_percent={percent}"
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {flag} > {VM_MALWARE_LOG} 2>&1 &"

            display_cmd = run_cmd.replace(SSH_PASS, '***')
            print(f"      [>] Bash Command: {display_cmd}")   

            client.exec_command(run_cmd)

            pbar = tqdm(total=FULL_RUN_DURATION, desc="      รวบรวมเหตุการณ์")
            for i in range(0, FULL_RUN_DURATION, 10):
                time.sleep(10)
                _, stdout_cnt, _ = client.exec_command(f"sudo wc -l {VM_SENSOR_LOG} 2>/dev/null | cut -d' ' -f1")
                cmd_top_cpu = "ps -Ao comm,pcpu --sort=-pcpu | awk 'NR>1 && $2>0.0 && $1!=\"ps\" && $1!=\"awk\" && $1!=\"sshd\" && $1!=\"bash\" && $1!=\"systemd\" && $1!=\"top\" {print $1\" (\"$2\"%)\"; exit}'"
                _, stdout_cpu, _ = client.exec_command(cmd_top_cpu)
                
                try:
                    cnt = int(stdout_cnt.read().decode().strip() or "0")
                    cpu_proc = stdout_cpu.read().decode().strip()
                    pbar.set_description(f"      Events: {max(0, cnt-1):,} | 🎯 Top CPU: {cpu_proc if cpu_proc else 'Idle'}")
                except: pass
                pbar.update(10)
            pbar.close()

            print(f"      [*] หมดเวลา! กำลังบังคับหยุดโปรแกรมทั้งหมด...")
            
            # บังคับหยุด Malware
            client.exec_command(f"sudo pkill -9 -f {exec_name}")
            
            # [NEW] บังคับหยุด Benign Simulator และ Process ลูกของมัน (Firefox, LibreOffice, 7z)
            client.exec_command(f"sudo pkill -9 -f {os.path.basename(VM_BENIGN_SCRIPT)}")
            client.exec_command("sudo pkill -9 -f firefox")
            client.exec_command("sudo pkill -9 -f soffice")
            client.exec_command("sudo pkill -9 -f 7z")

            client.exec_command("sudo pkill -SIGINT -f sensor_full.py")
            client.exec_command("sudo pkill -SIGINT -f biosnoop") 
            time.sleep(5) 
            
            round_dir.mkdir(exist_ok=True)
            
            with client.open_sftp() as sftp:
                sftp.get(VM_SENSOR_LOG, str(round_dir / "temp_raw.csv"))
                
                # ดึง Log ของ Benign Simulator มาไว้ดูด้วยเผื่อต้องการเช็ค Error
                try: sftp.get(VM_BENIGN_LOG, str(round_dir / "benign_sim.log"))
                except: pass
                
                # ดึง Manifest ของ Benign (ถ้ามีการสร้างไว้)
                try: sftp.get("/media/sukrit/512GB/benign_active_work/run_manifest.jsonl", str(round_dir / "benign_manifest.jsonl"))
                except: pass
                
                try:
                    bio_log_path = round_dir / "biosnoop_block_io.log"
                    sftp.get(VM_BIOSNOOP_LOG, str(bio_log_path))
                    df_bio = pd.read_csv(bio_log_path, sep=r'\s+', on_bad_lines='skip', engine='python')
                    if not df_bio.empty:
                        df_bio.columns = df_bio.columns.astype(str)
                        df_bio.to_parquet(round_dir / "biosnoop_block_io.parquet", index=False)
                    bio_log_path.unlink(missing_ok=True) 
                except Exception: pass

            self.generate_outputs(round_dir / "temp_raw.csv", round_dir, family, malware_hash, v_count)

        finally:
            if self.ssh: self.ssh.close()

if __name__ == "__main__":
    orch = MalwareOrchestrator()
    
    # รัน IceFire เพื่อทดสอบ
    targets = [
        {"family": "Akira", "zip": "1bf45e64429f10dd0978551f06c92af4ebe38e27c2e18fcb60e7c8145f54ead6.zip"} 
    ]
    
    for set_num in range(1, 6):
        orch.vm_real_source = f"/media/sukrit/512GB/Benign/data/Set{set_num}"
        orch.data_source = f"Set{set_num}"
        
        print("\n" + "="*65)
        print(f"🎬 เริ่มต้นการทดสอบ: {orch.data_source} (Malware + Benign Mixed)")
        print("="*65)
        
        for mw in targets: 
            orch.run_round(mw, percent=100)

    print("\n🏁 การเก็บข้อมูลทั้งหมดเสร็จสมบูรณ์")
    if AUTO_POWER_OFF_VM: orch.run_vbox(["controlvm", VM_NAME, "poweroff"])