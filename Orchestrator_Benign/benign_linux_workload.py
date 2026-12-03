#!/usr/bin/env python3
import os
import time
import random
import shutil
import argparse
import subprocess

# --- CONFIGURATION ---
DATA_ROOT = "/media/nattatiya/512GB/Benign/data"
WORKSPACE = "/media/nattatiya/512GB/benign_active_work"
ARCHIVE_PASSWORD = "napierone"

PATHS = {
    "NAPIER_TINY": [os.path.join(DATA_ROOT, "Set1"), os.path.join(DATA_ROOT, "Set3")],
    "NAPIER_SMALL": [os.path.join(DATA_ROOT, "Set1"), os.path.join(DATA_ROOT, "Set2")],
    "IN_HOUSE": [os.path.join(DATA_ROOT, "Set1"), os.path.join(DATA_ROOT, "Set2")],
    "DOWNLOADS": [os.path.join(DATA_ROOT, "Set3"), os.path.join(DATA_ROOT, "Set5")],
    "PICTURES": [os.path.join(DATA_ROOT, "Set2")]
}

class RealisticBenignSim:
    def __init__(self, set_id):
        self.set_id = set_id
        self.all_files = []
        self.task_count = 0
        self.refresh_file_list()

    def _get_files_with_limit(self, paths, size_limit_gb=None, split_part=None):
        if isinstance(paths, str):
            paths = [paths]
        temp = []
        for path in paths:
            if not os.path.exists(path): continue
            for root, _, files in os.walk(path):
                for f in files:
                    f_path = os.path.join(root, f)
                    try: temp.append((f_path, os.path.getsize(f_path)))
                    except Exception: continue
        temp.sort()
        if split_part:
            mid = len(temp) // 2
            temp = temp[:mid] if split_part == 'A' else temp[mid:]
        res = []
        if size_limit_gb:
            lim = size_limit_gb * 1024 * 1024 * 1024
            curr = 0
            for p, s in temp:
                res.append(p); curr += s
                if curr >= lim: break
        else: res = [f[0] for f in temp]
        return res

    def refresh_file_list(self):
        print(f"[*] 🛠️ Set {self.set_id} Setup", flush=True)
        if self.set_id in [1, 2]:
            self.all_files += self._get_files_with_limit(PATHS["NAPIER_TINY"])
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=6.0)
        elif self.set_id in [3, 4]:
            self.all_files += self._get_files_with_limit(PATHS["NAPIER_SMALL"])
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
            self.all_files += self._get_files_with_limit(PATHS["DOWNLOADS"], size_limit_gb=10.0)
        elif self.set_id == 5:
            self.all_files += self._get_files_with_limit(PATHS["NAPIER_SMALL"])
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
            self.all_files += self._get_files_with_limit(PATHS["DOWNLOADS"], size_limit_gb=10.0)
            self.all_files += self._get_files_with_limit(PATHS["PICTURES"], size_limit_gb=57.0)
        elif self.set_id == 6:
            self.all_files += self._get_files_with_limit(PATHS["PICTURES"], size_limit_gb=57.0)
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
        elif self.set_id == 7:
            self.all_files += self._get_files_with_limit(PATHS["PICTURES"], split_part='A')
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
        elif self.set_id == 8:
            self.all_files += self._get_files_with_limit(PATHS["PICTURES"], split_part='B')
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
        elif self.set_id == 9:
            self.all_files += self._get_files_with_limit(PATHS["IN_HOUSE"], size_limit_gb=11.3)
            self.all_files += self._get_files_with_limit(PATHS["DOWNLOADS"], size_limit_gb=10.0)
        print(f"[*] 📂 Pool Size: {len(self.all_files):,} files", flush=True)

    def task_archiving_ops(self):
        self.task_count += 1
        mode = random.choice(['COMPRESS', 'EXTRACT'])
        if mode == 'COMPRESS' and self.all_files:
            print(f"[{self.task_count}] 📦 กิจกรรม: การบีบอัดไฟล์ (7z)...", flush=True)
            sel = random.sample(self.all_files, min(len(self.all_files), 100))
            name = os.path.join(WORKSPACE, f"backup_{int(time.time())}.7z")
            subprocess.run(["7z", "a", name] + sel, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"   >> สำเร็จ: สร้าง {os.path.basename(name)}", flush=True)
        else:
            exts = ('.zip', '.7z', '.rar', '.tar.gz')
            pool = [f for f in self.all_files if f.lower().endswith(exts)]
            if pool:
                print(f"[{self.task_count}] 🔓 กิจกรรม: การแตกไฟล์บีบอัด...", flush=True)
                target = random.choice(pool)
                out = os.path.join(WORKSPACE, f"ext_{int(time.time())}")
                subprocess.run(["7z", "x", target, f"-o{out}", f"-p{ARCHIVE_PASSWORD}", "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"   >> สำเร็จ: แตกไฟล์ {os.path.basename(target)}", flush=True)

    def task_user_encryption(self):
        if not self.all_files: return
        self.task_count += 1
        print(f"[{self.task_count}] 🔐 กิจกรรม: การเข้ารหัสไฟล์ส่วนตัว (GPG)...", flush=True)
        target = random.choice(self.all_files)
        out = os.path.join(WORKSPACE, os.path.basename(target) + ".gpg")
        cmd = f"echo '{ARCHIVE_PASSWORD}' | gpg --batch --yes --passphrase-fd 0 -c -o {out} {target}"
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"   >> สำเร็จ: เข้ารหัส {os.path.basename(target)}", flush=True)

    def task_secure_delete(self):
        self.task_count += 1
        print(f"[{self.task_count}] 🧹 กิจกรรม: การลบไฟล์แบบปลอดภัย...", flush=True)
        tmp = os.path.join(WORKSPACE, f"shred_{int(time.time())}.tmp")
        with open(tmp, "wb") as f: f.write(os.urandom(1024 * 1024 * 5))
        subprocess.run(["shred", "-u", "-n", "3", tmp], stdout=subprocess.DEVNULL)
        print(f"   >> สำเร็จ: ล้างข้อมูลไฟล์เรียบร้อย", flush=True)

    def task_dev_work(self):
        self.task_count += 1
        print(f"[{self.task_count}] 👩‍💻 กิจกรรม: งานพัฒนาซอฟต์แวร์...", flush=True)
        dev_dir = os.path.join(WORKSPACE, f"dev_{int(time.time())}")
        os.makedirs(dev_dir, exist_ok=True)
        subprocess.run(["git", "init"], cwd=dev_dir, stdout=subprocess.DEVNULL)
        src = os.path.join(dev_dir, "app.c")
        with open(src, "w") as f: f.write('#include <stdio.h>\nint main(){return 0;}')
        subprocess.run(["gcc", src, "-o", os.path.join(dev_dir, "app")], stdout=subprocess.DEVNULL)
        print(f"   >> สำเร็จ: Compile โปรแกรมเรียบร้อย", flush=True)

    def task_doc_edit(self):
        if not self.all_files: return
        self.task_count += 1
        print(f"[{self.task_count}] 📝 กิจกรรม: การแก้ไขเอกสาร...", flush=True)
        docs = [f for f in self.all_files if f.endswith(('.doc', '.docx', '.txt', '.pdf'))]
        if docs:
            t = random.choice(docs)
            out = os.path.join(WORKSPACE, f"edit_{os.path.basename(t)}")
            with open(out, "wb") as f: f.write(os.urandom(5000))
            print(f"   >> สำเร็จ: บันทึกการแก้ไข", flush=True)

    def task_disk_ops(self):
        if not self.all_files: return
        self.task_count += 1
        print(f"[{self.task_count}] 📂 กิจกรรม: การคัดลอกและย้ายไฟล์...", flush=True)
        src = random.choice(self.all_files)
        dst = os.path.join(WORKSPACE, "copy_" + os.path.basename(src))
        shutil.copy2(src, dst)
        print(f"   >> สำเร็จ: จัดระเบียบไฟล์เรียบร้อย", flush=True)

    def task_web_browsing(self):
        self.task_count += 1
        print(f"[{self.task_count}] 🌐 กิจกรรม: จำลองการท่องเว็บ...", flush=True)
        urls = [
            "https://en.wikipedia.org/wiki/Computer_security",
            "https://github.com/torvalds/linux",
            "https://ubuntu.com/",
            "https://www.kernel.org/",
            "https://news.ycombinator.com/"
        ]
        target_url = random.choice(urls)
        out_file = os.path.join(WORKSPACE, f"web_{int(time.time())}.html")
        
        try:
            # พยายามใช้ Firefox ในโหมด Headless เพื่อให้เกิด Process Tree และ File Cache ที่สมจริง
            with open(out_file, 'w', encoding='utf-8') as f:
                subprocess.run(["firefox", "--headless", "--dump-dom", target_url], stdout=f, stderr=subprocess.DEVNULL, timeout=15)
        except (subprocess.TimeoutExpired, FileNotFoundError):
            # ถ้าไม่มี Firefox หรือทำงานนานเกินไป ให้ Fallback ไปใช้ wget แทน
            subprocess.run(["wget", "-q", "-O", out_file, target_url], stderr=subprocess.DEVNULL)
        
        print(f"   >> สำเร็จ: โหลดหน้าเว็บ {target_url}", flush=True)

    def run(self, duration):
        print(f"BENIGN_PID:{os.getpid()}", flush=True)
        if not os.path.exists(WORKSPACE): os.makedirs(WORKSPACE, exist_ok=True)
        start = time.time()
        tasks = [self.task_archiving_ops, self.task_user_encryption, self.task_secure_delete,
                 self.task_dev_work, self.task_doc_edit, self.task_disk_ops, self.task_web_browsing]
        try:
            while (time.time() - start) < duration:
                random.choice(tasks)()
                time.sleep(random.uniform(0.5, 2.0))
                if self.task_count % 30 == 0:
                    shutil.rmtree(WORKSPACE, ignore_errors=True)
                    os.makedirs(WORKSPACE, exist_ok=True)
        finally: print(f"\n[*] ✅ Finished. Total: {self.task_count}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=int, default=1000)
    parser.add_argument('--set', type=int, default=1)
    parser.add_argument('--profile', type=str, default='Mixed')
    parser.add_argument('--data-root', type=str, default='')
    args = parser.parse_args()
    RealisticBenignSim(args.set).run(args.duration)