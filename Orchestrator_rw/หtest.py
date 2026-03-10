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
# --- CONFIGURATION V15.0 (Auto Power-Off Option) ---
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

VM_SENSOR_LOG = "/tmp/raw_data.csv"
VM_MALWARE_LOG = "/tmp/mw.log"
VM_BIOSNOOP_LOG = "/tmp/biosnoop.log"

DISK_SIZE_GIB = 512
FULL_RUN_DURATION = 300 

# [NEW] ตัวเลือกสำหรับสั่งปิด VM อัตโนมัติเมื่อรันครบทุกลูป (True = เปิดใช้, False = ปิดไว้)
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
        
        print(f"      [*] กำลังวิเคราะห์และทำแผนที่โครงสร้างโฟลเดอร์ (สแกนรวมโฟลเดอร์ย่อยทั้งหมด)...")
        
        map_cmd = f"echo '{SSH_PASS}' | sudo -S bash -c \"find -L '{self.vm_real_source}' -type f > /tmp/target_file_list.log\""
        _, stdout_map, _ = client.exec_command(map_cmd)
        stdout_map.channel.recv_exit_status() 
        
        _, stdout_wc, _ = client.exec_command("wc -l < /tmp/target_file_list.log")
        count_str = stdout_wc.read().decode().strip()
        
        try:
            total_files = int(count_str)
        except ValueError:
            total_files = 0
        
        client.exec_command(f"sudo rm -f /tmp/scan.log /tmp/payloads.txt")

        print(f"      ✅ Target Profile Ready: {self.vm_real_source} | Files: {total_files:,}")
        return total_files

    def generate_outputs(self, csv_path, round_dir, family, malware_hash, victim_count):
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            if df.empty: return False
            start_ts = df['Timestamp'].min()
            
            proc_col = 'ProcessName' if 'ProcessName' in df.columns else 'Command'
            path_col = 'Path' if 'Path' in df.columns else ('Filename' if 'Filename' in df.columns else 'File_1')
            size_col = 'Size' if 'Size' in df.columns else 'Bytes'
            opcode_col = 'OpCode' if 'OpCode' in df.columns else 'Action'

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

            print(f"      [*] กำลังประกอบร่างโครงสร้างไฟล์และแปลงเป็น Parquet...")
            
            file_map = {}
            list_path = round_dir / "target_file_list.log"
            if list_path.exists():
                with open(list_path, 'r', encoding='utf-8') as f_list:
                    for line in f_list:
                        full_path_str = line.strip()
                        if full_path_str:
                            b_name = os.path.basename(full_path_str)
                            d_name = os.path.dirname(full_path_str)
                            file_map[b_name] = d_name

            map_count = len(file_map)
            print(f"      ✅ Path Mapping โหลดสำเร็จ: {map_count:,} รายการ")
            if map_count > 0:
                print("      [ตัวอย่าง Path Mapping (3 รายการแรก)]:")
                for i, k in enumerate(list(file_map.keys())[:3]):
                    print(f"        {i+1}. {k}  =>  {file_map[k]}")

            known_exts = ['.akira', '.akiranew', '.locked', '.blackbasta', '.basta', '.aes', '.enc', '.crypt', '.crypted', '.kitty']

            def smart_path_fix(val):
                f = str(val)
                if f.startswith('/') or f.startswith('['): 
                    return f
                
                if f in file_map:
                    return f"{file_map[f]}/{f}"
                
                f_lower = f.lower()
                for ext in known_exts:
                    if f_lower.endswith(ext):
                        orig_name = f[:-len(ext)]
                        if orig_name in file_map:
                            return f"{file_map[orig_name]}/{f}"
                
                return f"{self.vm_real_source}/{f}"

            rec = pd.DataFrame()
            rec['Timestamp'] = (df['Timestamp'] - start_ts) / 1e9
            rec['Process ID'] = df['PID']
            rec['Process Name'] = df[proc_col].fillna('[unknown]').astype(str)
            
            if df[opcode_col].dtype == object:
                rec['OpCode'] = df[opcode_col].astype(str).str.upper().map(ACTION_TO_OPCODE).fillna(0).astype(int)
            else:
                rec['OpCode'] = df[opcode_col].fillna(0).astype(int)
                
            rec['Path Name'] = df[path_col].fillna('[unknown]').apply(smart_path_fix)
            rec['Offset (Bytes)'] = df['Offset'].fillna(0).astype(int) if 'Offset' in df.columns else 0
            rec['Size (Bytes)'] = df[size_col].fillna(0).astype(int)
            
            for col in ['WaR', 'RaR', 'RaW', 'WaW', 'WaR Lapse', 'RaR Lapse', 'RaW Lapse', 'WaW Lapse']:
                rec[col] = 0.0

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
                "Type": "RW", 
                "Virus Family": family, 
                "SHA-256": malware_hash, 
                "Benign Tasks": "None",
                "Duration": round(rec['Timestamp'].max(), 2), 
                "No. of Commands": len(df),
                "Read Traffic": round(r_bytes / (1024**2), 2),
                "Write Traffic": round(w_bytes / (1024**2), 2),
                "Disk Size": f"{DISK_SIZE_GIB}GB",
                "Victim Data": self.data_source,
                "Source": f"In-house (V14.8 Real-time Tracker - {self.data_source})",
                "OS": "Linux (Ubuntu)",
                "Malware Events (Label 1)": int(total_malware),
                "Benign/System Events (Label 0)": int(total_benign)
            }
            with open(round_dir / "recording_metadata.json", "w") as f: 
                json.dump(meta, f, indent=4)
                
            print(f"      ✅ Labeling สรุป: พบมัลแวร์ {total_malware:,} เหตุการณ์")
            return True
            
        except Exception as e: 
            print(f"      [✘] เกิดข้อผิดพลาดในการสร้าง Output: {e}")
            return False

    def run_round(self, mw, percent=100):
        family, zip_file = mw['family'], mw['zip']
        malware_hash = Path(zip_file).stem
        
        # เพิ่ม self.data_source ลงในชื่อโฟลเดอร์ผลลัพธ์ด้วย จะได้รู้ว่ารันจาก Set ไหน
        round_dir = BASE_DATA_DIR / f"RUN_{family}_{self.data_source}_{datetime.now().strftime('%H%M%S')}"
        
        # [REMOVED] ลบการสร้างโฟลเดอร์ตรงนี้ออก เพื่อป้องกันโฟลเดอร์ขยะ
        # round_dir.mkdir(exist_ok=True)

        print(f"\n🚀 เริ่มการทดลอง: {family} ({percent}%) -> Target: {self.data_source}")
        self.run_vbox(["controlvm", VM_NAME, "poweroff"]); time.sleep(2)
        self.run_vbox(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
        self.run_vbox(["startvm", VM_NAME, "--type", "headless"]); time.sleep(35)
        
        if not self.get_ssh():
            print("      ❌ Error: SSH Connection Failed"); return
            
        v_count = self.prepare_environment()
        if v_count == 0:
            print("      ❌ Error: ข้อมูลเหยื่อไม่พร้อม ข้ามรอบการรัน"); return
        
        client = self.get_ssh()
        
        # [NEW] ดึงไฟล์ Path Mapping มาหลบภัยที่เครื่อง Host ก่อนปล่อยมัลแวร์
        temp_map_file = BASE_DATA_DIR / f"temp_map_{family}.log"
        try:
            with client.open_sftp() as sftp:
                sftp.get("/tmp/target_file_list.log", str(temp_map_file))
        except Exception as e:
            print(f"      ⚠️ ไม่สามารถดึงไฟล์ Path Mapping ล่วงหน้าได้: {e}")

        try:
            client.exec_command(f"sudo rm -f {VM_SENSOR_LOG} {VM_MALWARE_LOG} {VM_BIOSNOOP_LOG}")
            client.exec_command(f"nohup sudo python3 {VM_SENSOR_PATH} > /tmp/sensor.log 2>&1 &")
            
            print(f"      [*] กำลังเริ่มต้น Block-Layer Sensor (biosnoop)...")
            find_bs = "if [ -x /usr/sbin/biosnoop-bpfcc ]; then echo '/usr/sbin/biosnoop-bpfcc'; elif [ -x /usr/sbin/biosnoop ]; then echo '/usr/sbin/biosnoop'; else echo 'NOT_FOUND'; fi"
            _, stdout_bs, _ = client.exec_command(find_bs)
            bs_path = stdout_bs.read().decode().strip()
            
            if bs_path != "NOT_FOUND":
                client.exec_command(f"sudo bash -c 'PYTHONUNBUFFERED=1 stdbuf -oL nohup {bs_path} > {VM_BIOSNOOP_LOG} 2>/dev/null &'")
            else:
                print("      ⚠️ ไม่พบเครื่องมือ biosnoop ในระบบ")
            time.sleep(5)

            client.exec_command(f"rm -rf {VM_WORK_DIR} && mkdir -p {VM_WORK_DIR}")
            zip_target_path = f"{VM_RW_BASE}/{family}/{zip_file}"
            stdin, stdout, stderr = client.exec_command(f"7z x -p{UNZIP_PASS} -o{VM_WORK_DIR} -y '{zip_target_path}'")
            stdout.channel.recv_exit_status() 

            _, stdout, _ = client.exec_command(f"find {VM_WORK_DIR} -type f ! -name '*.txt' ! -name '*.md' | head -n 1")
            exec_p = stdout.read().decode().strip()
            
            if not exec_p:
                print(f"      ❌ \033[91mError: หาไฟล์มัลแวร์ไม่พบ\033[0m")
                return 

            exec_name = os.path.basename(exec_p)
            
            _, stdout_chmod, stderr_chmod = client.exec_command(f"echo '{SSH_PASS}' | sudo -S chmod +x '{exec_p}'")
            chmod_status = stdout_chmod.channel.recv_exit_status()
            
            print(f"      [*] กำลังรัน: {exec_name}")
            
            if family.lower() == "blackbasta":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "hellokitty":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} -v -d {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "ransomexx":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            elif family.lower() == "icefire":
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {self.vm_real_source} > {VM_MALWARE_LOG} 2>&1 &"
            else:
                flag = f"--encryption_path={self.vm_real_source} --id=VDbAYZkdIB --encryption_percent={percent}"
                run_cmd = f"cd {VM_WORK_DIR} && echo '{SSH_PASS}' | sudo -S nohup ./{exec_name} {flag} > {VM_MALWARE_LOG} 2>&1 &"
                
            print(f"      [>] Command: {run_cmd}")
            client.exec_command(run_cmd)

            pbar = tqdm(total=FULL_RUN_DURATION, desc="      รวบรวมเหตุการณ์")
            for i in range(0, FULL_RUN_DURATION, 10):
                time.sleep(10)
                
                # 1. เช็ค Event Count
                _, stdout_cnt, _ = client.exec_command(f"sudo wc -l {VM_SENSOR_LOG} 2>/dev/null | cut -d' ' -f1")
                
                # 2. [FIXED] เช็ค Active Process ดึงจาก CPU ล้วนๆ (ตัดพวกคำสั่งระบบของเราออก)
                cmd_top_cpu = "ps -Ao comm,pcpu --sort=-pcpu | awk 'NR>1 && $2>0.0 && $1!=\"ps\" && $1!=\"awk\" && $1!=\"sshd\" && $1!=\"bash\" && $1!=\"python3\" && $1!=\"systemd\" && $1!=\"top\" {print $1\" (\"$2\"%)\"; exit}'"
                _, stdout_cpu, _ = client.exec_command(cmd_top_cpu)
                
                try:
                    cnt_str = stdout_cnt.read().decode().strip()
                    cnt = int(cnt_str) if cnt_str.isdigit() else 0
                    
                    cpu_proc = stdout_cpu.read().decode().strip()
                    active_proc = cpu_proc if cpu_proc else "Idle"
                    
                    pbar.set_description(f"      เหตุการณ์: {max(0, cnt-1):,} | 🎯 Active Proc: {active_proc}")
                except: pass
                pbar.update(10)
            pbar.close()

            print(f"      [*] หมดเวลา! กำลังบังคับหยุดมัลแวร์: {exec_name}")
            client.exec_command(f"sudo pkill -9 -f {exec_name}")

            client.exec_command("sudo pkill -SIGINT -f sensor_full.py")
            client.exec_command("sudo pkill -SIGINT -f biosnoop") 
            time.sleep(5) 
            
            # [NEW] สร้างโฟลเดอร์ก็ต่อเมื่อรันจนจบเวลาและพร้อมจะดึงข้อมูลแล้วเท่านั้น
            round_dir.mkdir(exist_ok=True)
            
            # [NEW] ย้ายไฟล์ Mapping ที่ดึงมาตั้งแต่ต้น เข้าไปในโฟลเดอร์ผลลัพธ์
            if temp_map_file.exists():
                temp_map_file.rename(round_dir / "target_file_list.log")
                print(f"      ✅ โหลดไฟล์ Path Mapping สำเร็จ (กู้ภัยก่อนโดนเข้ารหัส)")
            else:
                print(f"      ⚠️ ไม่พบไฟล์ Path Mapping ที่ดึงไว้ตอนแรก")
            
            with client.open_sftp() as sftp:
                sftp.get(VM_SENSOR_LOG, str(round_dir / "temp_raw.csv"))
                
                try:
                    bio_log_path = round_dir / "biosnoop_block_io.log"
                    sftp.get(VM_BIOSNOOP_LOG, str(bio_log_path))
                    df_bio = pd.read_csv(bio_log_path, sep=r'\s+', on_bad_lines='skip', engine='python')
                    if not df_bio.empty:
                        df_bio.columns = df_bio.columns.astype(str)
                        bio_parquet_path = round_dir / "biosnoop_block_io.parquet"
                        df_bio.to_parquet(bio_parquet_path, index=False)
                    bio_log_path.unlink(missing_ok=True) 
                except Exception: pass

            self.generate_outputs(round_dir / "temp_raw.csv", round_dir, family, malware_hash, v_count)

        finally:
            # ล้างไฟล์ temp ทิ้งหากทำงานไม่จบแล้วเกิด error
            if 'temp_map_file' in locals() and temp_map_file.exists():
                try: temp_map_file.unlink()
                except: pass
            if self.ssh: self.ssh.close()

if __name__ == "__main__":
    orch = MalwareOrchestrator()
    
    # ⚠️ อย่าลืมแก้ชื่อ .zip ให้ตรงกับไฟล์ในเครื่องของคุณนะครับ
    targets = [
        {"family": "IceFire", "zip": "e9cc7fdfa3cf40ff9c3db0248a79f4817b170f2660aa2b2ed6c551eae1c38e0b.zip"} 
    ]
    
    # วนลูป 5 เซ็ตข้อมูล
    for set_num in range(1, 6):
        orch.vm_real_source = f"/media/sukrit/512GB/Benign/data/Set{set_num}"
        orch.data_source = f"Set{set_num}"
        
        print("\n" + "="*65)
        print(f"🎬 เริ่มต้นการทดสอบกับข้อมูลเหยื่อ: {orch.data_source} ({orch.vm_real_source})")
        print("="*65)
        
        for mw in targets: 
            orch.run_round(mw, percent=100)

    # --- [NEW] สรุปผลและปิด VM เมื่อทำงานเสร็จสิ้นทุกลูป ---
    print("\n" + "="*65)
    print("🏁 การเก็บข้อมูลทั้งหมดเสร็จสมบูรณ์ (Finished All Sets)")
    
    if AUTO_POWER_OFF_VM:
        print(f"🔌 [Auto Power-Off] กำลังสั่งปิด VM ({VM_NAME}) เพื่อประหยัดทรัพยากรระบบ...")
        orch.run_vbox(["controlvm", VM_NAME, "poweroff"])
        time.sleep(3)
        print("💤 VM ปิดการทำงานเรียบร้อยแล้ว!")
    else:
        print(f"💡 [Auto Power-Off] ปิดใช้งานอยู่ - VM ({VM_NAME}) จะยังคงทำงานต่อไป")
    print("="*65 + "\n")