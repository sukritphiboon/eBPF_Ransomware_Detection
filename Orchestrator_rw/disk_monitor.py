import shutil
import time
import socket
import requests
import datetime

# =========================================================================
# --- CONFIGURATION (การตั้งค่า) ---
# =========================================================================

# ไดรฟ์ที่ต้องการตรวจสอบ (เช่น "C:\\", "D:\\", "/")
MONITOR_PATHS = ["C:\\", "D:\\"]

# เกณฑ์ขั้นต่ำ (Threshold)
# ถ้า % การใช้งานเกิน THRESHOLD_PERCENT ให้แจ้งเตือน (เช่น 90%)
THRESHOLD_PERCENT = 90
# หรือถ้าพื้นที่ว่างเหลือน้อยกว่า MIN_FREE_GB (เช่น 10 GB) ให้แจ้งเตือน
MIN_FREE_GB = 10

# LINE Notify Token (ใส่ Token ของคุณที่นี่)
LINE_NOTIFY_TOKEN = "" 

# ความถี่ในการตรวจสอบ (วินาที) - เช่น 300 วินาที = 5 นาที
CHECK_INTERVAL = 300

# ระยะเวลา Cooldown การแจ้งเตือนซ้ำ (วินาที) - เช่น 3600 = 1 ชั่วโมง
ALERT_COOLDOWN = 3600

# =========================================================================

last_alert_time = {}

def send_line_notify(message):
    """ส่งข้อความแจ้งเตือนผ่าน Line Notify"""
    if not LINE_NOTIFY_TOKEN:
        print(f"[!] No LINE Token provided. Message: {message}")
        return

    url = "https://notify-api.line.me/api/notify"
    headers = {"Authorization": f"Bearer {LINE_NOTIFY_TOKEN}"}
    payload = {"message": message}
    
    try:
        response = requests.post(url, headers=headers, data=payload)
        if response.status_code == 200:
            print(f"      ✅ Notification sent: {message}")
        else:
            print(f"      ❌ Failed to send notification: {response.status_code}")
    except Exception as e:
        print(f"      ❌ Error sending notification: {e}")

def check_disk_space(silent=False):
    hostname = socket.gethostname()
    
    for path in MONITOR_PATHS:
        try:
            total, used, free = shutil.disk_usage(path)
            
            total_gb = total / (1024**3)
            used_gb = used / (1024**3)
            free_gb = free / (1024**3)
            percent_used = (used / total) * 100
            
            if not silent:
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Checking {path}: Used {percent_used:.1f}% | Free {free_gb:.2f} GB")

            # ตรวจสอบเงื่อนไข
            if percent_used >= THRESHOLD_PERCENT or free_gb < MIN_FREE_GB:
                current_time = time.time()
                
                # เช็ค Cooldown
                if path not in last_alert_time or (current_time - last_alert_time[path] > ALERT_COOLDOWN):
                    msg = (f"\n⚠️ WARNING: Disk Space Low on {hostname}!\n"
                           f"Path: {path}\n"
                           f"Usage: {percent_used:.1f}% (Used: {used_gb:.2f} GB / Total: {total_gb:.2f} GB)\n"
                           f"Free: {free_gb:.2f} GB (Critical < {MIN_FREE_GB} GB)")
                    send_line_notify(msg)
                    last_alert_time[path] = current_time
                    
        except Exception as e:
            print(f"Error checking {path}: {e}")

def run_monitor_loop(stop_event):
    """ฟังก์ชันสำหรับรัน Loop ตรวจสอบใน Background Thread"""
    print(f"🚀 Disk Monitor running in background (Interval: {CHECK_INTERVAL}s)...")
    while not stop_event.is_set():
        check_disk_space(silent=True) # รันแบบเงียบเพื่อไม่ให้รบกวนหน้าจอ Orchestrator
        # Sleep แบบแบ่งช่วงเพื่อให้หยุดได้ทันทีเมื่อสั่ง stop
        for _ in range(CHECK_INTERVAL):
            if stop_event.is_set(): return
            time.sleep(1)

if __name__ == "__main__":
    print("🚀 Starting Disk Space Monitor...")
    print(f"   - Monitoring: {MONITOR_PATHS}")
    print(f"   - Alert Threshold: Used > {THRESHOLD_PERCENT}% OR Free < {MIN_FREE_GB} GB")
    
    try:
        while True:
            check_disk_space()
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        print("\n🛑 Monitor stopped.")