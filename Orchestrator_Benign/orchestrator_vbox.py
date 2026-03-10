import subprocess
import time
import paramiko
import os
import sys
import socket
from datetime import datetime
from tqdm import tqdm

# --- CONFIGURATION ---
VM_NAME = "CLEAR"                
SNAPSHOT_NAME = "clean_state"    
SSH_HOST = "127.0.0.1"
SSH_PORT = 2222                  
SSH_USER = "sukrit"              
SSH_PASS = "SuPh9732@123"        
LOCAL_DATA_DIR = "./dataset"     
EXPERIMENT_DURATION = 300  # ระยะเวลาการรันแต่ละรอบ (วินาที)

# --- [NEW] MODE SELECTION ---
# ตัวเลือก: "MIXED" (สลับกัน), "BENIGN_ONLY" (ปกติอย่างเดียว), "MALWARE_ONLY" (มัลแวร์อย่างเดียว)
RUN_MODE = "BENIGN_ONLY" 
TOTAL_ROUNDS = 10  # จำนวนรอบทั้งหมดที่ต้องการรัน
# ----------------------------

def get_vbox_path():
    vbox_path = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
    if os.path.exists(vbox_path): return vbox_path
    return "VBoxManage"

def run_vbox_cmd(args):
    subprocess.run([get_vbox_path()] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def wait_for_ssh(timeout=300, pbar=None):
    if pbar: pbar.set_description("Waiting for SSH (Booting)...")
    start = time.time()
    
    # เพิ่มระยะเวลารอเริ่มต้นเพื่อให้ระบบภายใน VM เริ่มต้นได้ดีขึ้น
    time.sleep(20)
    if pbar: pbar.update(20) 
    
    while time.time() - start < timeout:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            # เพิ่ม banner_timeout และ timeout เพื่อรับมือกับระบบที่ยังไม่พร้อม
            client.connect(
                SSH_HOST, 
                port=SSH_PORT, 
                username=SSH_USER, 
                password=SSH_PASS, 
                timeout=10, 
                banner_timeout=30
            )
            client.close()
            if pbar: pbar.set_description("SSH Connection Established")
            return
        except (paramiko.ssh_exception.SSHException, socket.timeout, socket.error):
            # หากเจอ Banner Error หรือ Timeout ให้รอสักครู่แล้วลองใหม่
            time.sleep(3)
            if pbar: 
                elapsed = int(time.time() - start)
                pbar.set_description(f"Retrying SSH ({elapsed}s elapsed)...")
                pbar.update(0)
    raise Exception("VM Boot Timeout - Could not connect to SSH")

def run_experiment(round_id, is_ransomware=False, ransom_mode="FULL"):
    scenario_type = "ATTACK_MIXED" if is_ransomware else "BENIGN_ONLY"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\n[{timestamp}] Round {round_id}/{TOTAL_ROUNDS}: {scenario_type} (Mode={ransom_mode})")
    
    # คำนวณเวลาคร่าวๆ สำหรับ Progress Bar
    total_steps = 10 + 40 + 10 + EXPERIMENT_DURATION + 5
    
    with tqdm(total=total_steps, unit="s", desc="Initializing...") as pbar:
        # 1. Revert VM
        pbar.set_description("Reverting Snapshot...")
        try: run_vbox_cmd(["controlvm", VM_NAME, "poweroff"])
        except: pass
        time.sleep(2)
        run_vbox_cmd(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
        time.sleep(1)
        run_vbox_cmd(["startvm", VM_NAME, "--type", "headless"])
        pbar.update(5)

        # 2. Wait for SSH
        try:
            wait_for_ssh(pbar=pbar)
        except Exception as e:
            print(f"\n[!] Failed to start VM: {e}")
            return
        
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        
        try:
            client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=10)
            
            # 3. Start Sensor
            pbar.set_description("Starting Sensor...")
            client.exec_command(f"sudo nohup python3 /home/{SSH_USER}/sensor_full.py > /dev/null 2>&1 &")
            time.sleep(2)
            client.exec_command("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches")
            pbar.update(5)

            # 4. Run Workload
            if is_ransomware:
                pbar.set_description(f"Running Malware ({ransom_mode})...")
                # รัน Ransomware ตามโหมดที่เลือก (ใช้เวลาตามพฤติกรรมของมัน)
                cmd = f"python3 /home/{SSH_USER}/ransomware_sim.py --mode {ransom_mode} --order random"
                stdin, stdout, stderr = client.exec_command(cmd)
                
                start_workload = time.time()
                while not stdout.channel.exit_status_ready():
                    time.sleep(1)
                    if (time.time() - start_workload) < EXPERIMENT_DURATION:
                        pbar.update(1)
                
                # หากทำงานเสร็จก่อนเวลา ให้เติม Progress Bar ให้เต็ม
                remaining = EXPERIMENT_DURATION - (time.time() - start_workload)
                if remaining > 0: pbar.update(remaining)
            else:
                pbar.set_description(f"Running Benign ({EXPERIMENT_DURATION}s)...")
                cmd = f"python3 /home/{SSH_USER}/benign_sim.py --duration {EXPERIMENT_DURATION}"
                client.exec_command(cmd)
                for _ in range(EXPERIMENT_DURATION):
                    time.sleep(1)
                    pbar.update(1)

            # 5. Stop & Download
            pbar.set_description("Collecting Data...")
            client.exec_command("sudo pkill -f python3")
            time.sleep(2)
            
            sftp = client.open_sftp()
            remote_csv = f"/home/{SSH_USER}/raw_data.csv"
            filename = f"{timestamp}_{scenario_type}_{ransom_mode}_Round{round_id}.csv"
            local_csv = os.path.join(LOCAL_DATA_DIR, filename)
            
            if not os.path.exists(LOCAL_DATA_DIR): os.makedirs(LOCAL_DATA_DIR)
            sftp.get(remote_csv, local_csv)
            sftp.close()
            pbar.update(5)
            pbar.set_description("Completed")

        except Exception as e:
            print(f"\n[!] Error during execution: {e}")
        finally:
            client.close()

if __name__ == "__main__":
    MODES = ["FULL", "INTERMITTENT", "HEADER"]
    
    print(f"=== Experiment Initialized ===")
    print(f"Mode: {RUN_MODE} | Rounds: {TOTAL_ROUNDS} | Duration: {EXPERIMENT_DURATION}s")
    
    # [NEW] บันทึกเวลาเริ่มต้นการทดลองทั้งหมด
    overall_start_time = time.time()
    
    # Progress Bar หลักสำหรับคุมจำนวนรอบ
    for i in range(1, TOTAL_ROUNDS + 1):
        # คำนวณว่ารอบนี้จะเป็น Benign หรือ Malware
        if RUN_MODE == "BENIGN_ONLY":
            is_mal = False
            current_mode = "NONE"
        elif RUN_MODE == "MALWARE_ONLY":
            is_mal = True
            current_mode = MODES[(i - 1) % len(MODES)] # สลับโหมดมัลแวร์ไปเรื่อยๆ
        else: # MIXED
            is_mal = (i % 2 == 0) # รอบคู่เป็น Malware
            # ถ้าเป็น Malware ให้สลับโหมดการโจมตี
            current_mode = MODES[((i // 2) - 1) % len(MODES)] if is_mal else "NONE"
            
        run_experiment(i, is_ransomware=is_mal, ransom_mode=current_mode)
        
        if i < TOTAL_ROUNDS:
            print(f"[Host] Cooldown between rounds...")
            time.sleep(10)

    # [NEW] คำนวณเวลาที่ใช้ทั้งหมด
    overall_end_time = time.time()
    total_seconds = int(overall_end_time - overall_start_time)
    
    # แปลงวินาทีเป็น HH:MM:SS
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    
    print(f"\n" + "="*60)
    print(f"🏁 ALL EXPERIMENT ROUNDS FINISHED SUCCESSFULLY!")
    print(f"📊 Total Rounds Processed: {TOTAL_ROUNDS}")
    print(f"⏱️ Total Time Elapsed: {hours:02d}:{minutes:02d}:{seconds:02d}")
    print(f"📅 Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)