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

# สำหรับ Benign ยังคงใช้เวลาคุม แต่ Malware จะปล่อยรันอิสระ (Full EPS)
BENIGN_DURATION = 1900  

# --- [EXECUTION PLAN] ---
EXECUTION_SEQUENCE = (
    ["HEADER"] * 14 + 
    ["FULL"] * 7 + 
    ["INTERMITTENT"] * 7
)
TOTAL_ROUNDS = len(EXECUTION_SEQUENCE)

def get_vbox_path():
    vbox_path = r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
    if os.path.exists(vbox_path): return vbox_path
    return "VBoxManage"

def run_vbox_cmd(args):
    try:
        subprocess.run([get_vbox_path()] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except:
        pass

def wait_for_ssh(timeout=300):
    start = time.time()
    time.sleep(20)
    print(f"   [SSH] Connecting...", end="", flush=True)
    while time.time() - start < timeout:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=5)
            client.close()
            print(" Success!")
            return True
        except:
            print(".", end="", flush=True)
            time.sleep(5)
    return False

def run_experiment(round_id, is_ransomware=False, ransom_mode="FULL"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scenario_label = "ATTACK_ONLY" if is_ransomware else "BENIGN_ONLY"
    
    print(f"\n[{timestamp}] รอบที่ {round_id}/{TOTAL_ROUNDS}: {scenario_label} ({ransom_mode})")
    
    # 1. Reset VM State
    try: run_vbox_cmd(["controlvm", VM_NAME, "poweroff"])
    except: pass
    time.sleep(2)
    run_vbox_cmd(["snapshot", VM_NAME, "restore", SNAPSHOT_NAME])
    # ตั้งค่าให้รันแบบ headless โดยตรง
    run_vbox_cmd(["startvm", VM_NAME, "--type", "headless"])

    # 2. Wait SSH
    if not wait_for_ssh(): return 

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
        
        # 3. Setup Sensors
        client.exec_command(f"sudo nohup python3 /home/{SSH_USER}/sensor_full.py > /dev/null 2>&1 &")
        client.exec_command("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches")
        time.sleep(5)

        # 4. Run Workload with Real-time Feedback
        encrypted_count = 0
        
        if is_ransomware:
            print(f"   [Workload] Running Malware (Full Speed Mode)...")
            cmd = f"python3 /home/{SSH_USER}/ransomware_sim.py --mode {ransom_mode} --order random"
            stdin, stdout, stderr = client.exec_command(cmd)
            
            with tqdm(unit="s", desc="      Elapsed Time") as pbar:
                start_w = time.time()
                while not stdout.channel.exit_status_ready():
                    if stdout.channel.recv_ready():
                        line = stdout.readline()
                        if line:
                            clean_line = line.strip()
                            if "[+] Encrypted:" in clean_line:
                                encrypted_count += 1
                                pbar.set_postfix({"Encrypted": f"{encrypted_count:,} files"})
                                pbar.write(f"      {clean_line}")
                    
                    time.sleep(0.1)
                    pbar.n = int(time.time() - start_w)
                    pbar.refresh()
        else:
            print(f"   [Workload] Running Benign for {BENIGN_DURATION}s...")
            cmd = f"python3 /home/{SSH_USER}/benign_sim.py --duration {BENIGN_DURATION}"
            client.exec_command(cmd)
            with tqdm(total=BENIGN_DURATION, unit="s", desc="      Progress") as pbar:
                for _ in range(BENIGN_DURATION):
                    time.sleep(1)
                    pbar.update(1)

        # 5. Stop & Download Data
        print("   [Collecting] Stopping processes and downloading CSV...")
        client.exec_command("sudo pkill -f python3")
        time.sleep(3)
        sftp = client.open_sftp()
        filename = f"{timestamp}_{scenario_label}_{ransom_mode}_Round{round_id}.csv"
        sftp.get(f"/home/{SSH_USER}/raw_data.csv", os.path.join(LOCAL_DATA_DIR, filename))
        sftp.close()
        print(f"   [Done] Round {round_id} Finished. Total Encrypted: {encrypted_count:,} files")

    except Exception as e:
        print(f"\n[!] Error during execution: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    if not os.path.exists(LOCAL_DATA_DIR): os.makedirs(LOCAL_DATA_DIR)
    start_all = time.time()
    for i in range(1, TOTAL_ROUNDS + 1):
        run_experiment(i, is_ransomware=True, ransom_mode=EXECUTION_SEQUENCE[i-1])
        if i < TOTAL_ROUNDS:
            print(f"[Host] Cooldown 15s before next round...")
            time.sleep(15)
    print(f"\n✅ All Rounds Completed in {(time.time()-start_all)/60:.2f} mins")