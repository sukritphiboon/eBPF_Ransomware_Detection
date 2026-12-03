#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
strace_probe_blind_spot.py — Dynamic ground-truth probe for the §4.5.2 sensor
blind-spot claim (pwritev / preadv / io_uring / mmap).

พิสูจน์แบบ "เห็นกับตา" ว่ามัลแวร์เขียน encrypted content ผ่าน syscall อะไรจริง ๆ
โดยรันใต้ `strace -f` ในแซนด์บ็อกซ์ VM (RANLAB) ยิงใส่ dummy test files ที่แยก
directory (ไม่แตะ dataset จริง) แล้วนับ syscall เพื่อสรุปว่าเป็น blind spot ชนิดใด.

นี่คือรุ่น reusable ของขั้นตอน ad-hoc ที่เคยยืนยัน Akira 7/7 hashes (2026-07-09,
memory: sensor_blind_spot_pwritev_verified_2026_07_09). ค่า default = 2 Guunra
hashes ที่ enabled ใน malware_config.json.

การตัดสิน (verdict) ต่อ hash:
  - encrypted content ออกทาง pwritev/pwritev2/writev เท่านั้น  -> VECTORED_IO   (ยืนยันข้ออ้าง §4.5.2)
  - ออกทาง io_uring_enter                                       -> IO_URING      (blind spot คนละกลไก)
  - ออกทาง write/pwrite64                                       -> SENSOR_VISIBLE (ค้านข้ออ้าง — sensor เห็นได้)
  - ไม่มี content write เลย มีแต่ rename                         -> RENAME_ONLY    (ไม่ได้ rewrite ผ่าน hooked path)
  - เขียนผ่าน mmap + msync                                      -> MMAP          (blind spot mmap)

ความปลอดภัย: สคริปต์นี้ "รันมัลแวร์จริง" ใน VM. รันบน snapshot ที่ทิ้งได้เท่านั้น.
ใช้ --restore-snapshot เพื่อให้ restore snapshot (VBoxManage บน host) ก่อนเริ่ม.

ตัวอย่าง:
  python Orchestrator_rw/strace_probe_blind_spot.py
  python Orchestrator_rw/strace_probe_blind_spot.py --restore-snapshot
  python Orchestrator_rw/strace_probe_blind_spot.py --family Akira --hashes 12ac468c
"""

import os
import re
import sys
import time
import argparse
import subprocess
from datetime import datetime

# import config.py ที่อยู่ข้าง ๆ (โฟลเดอร์เดียวกัน) โดยไม่แคร์ว่ารันจาก cwd ไหน
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import config  # noqa: E402  (SSH_HOST/PORT/USER/PASS, VM_RW_BASE, VM_WORK_DIR, UNZIP_PASS, VM_NAME, SNAPSHOT_NAME)

try:
    import paramiko  # noqa: E402
except ImportError:
    sys.exit("[✘] ต้องมี paramiko — `pip install paramiko` (ตัวเดียวกับที่ orchestrator ใช้)")

# ---------------------------------------------------------------------------
# syscall ที่ trace: ครอบคลุมทุกช่องทาง write/read ที่ sensor เห็น + ที่มองไม่เห็น
# เรียง "ยาวก่อน" เพื่อให้ regex จับชื่อ syscall ถูกตัว (pwritev2 ก่อน pwritev ก่อน write)
# ---------------------------------------------------------------------------
SYSCALLS_ORDERED = [
    "pwritev2", "pwritev", "pwrite64", "writev", "write",
    "preadv2", "preadv", "pread64", "readv", "read",
    "io_uring_setup", "io_uring_enter", "io_uring_register",
    "mmap", "msync", "ftruncate",
    "renameat2", "renameat", "rename", "openat",
]
STRACE_TRACE = ",".join(SYSCALLS_ORDERED)
_ALT = "|".join(SYSCALLS_ORDERED)
# entry: 'name(' ติดกัน -> 'write(' ไม่ไปแมตช์กลาง 'pwrite64(' / 'pwritev('
_ENTER_RE = re.compile(r"(?<![\w])(" + _ALT + r")\(")
# resumed (จาก strace -f interleave): '<... name resumed>) = N' — ไม่นับ count ซ้ำ แต่เก็บ bytes
_RESUMED_RE = re.compile(r"<\.\.\.\s+(" + _ALT + r")\s+resumed>")
# return value = ตัวเลขหลัง '= ' ตัวสุดท้ายของบรรทัด (iov_len=NN ไม่มีช่องว่างจึงไม่โดน)
_RET_RE = re.compile(r"=\s+(-?\d+)")

WRITE_FAMILY = ("write", "pwrite64", "pwritev", "pwritev2", "writev")
VECTORED = ("pwritev", "pwritev2", "writev")
PLAIN_W = ("write", "pwrite64")

# families ที่เคยยืนยันว่า blind-spot-affected (default probe set)
DEFAULT_HASHES = {
    "Guunra": [
        "75cb7eb79a5fa0d388547520c6c452c700d38659080be074d70395729a0b578e",
        "5677dfad26045e271272bc98be2fd24e2f6d13737850ab1d9857fd58de05e9f9",
    ],
}

# CLI ต่อ family: {path} จะถูกแทนด้วย target dir ของ dummy files
# (ยึดตาม malware_profiles.json — Guunra = positional path)
FAMILY_CLI = {
    "Guunra": "'{exec_p}' '{path}'",
    "Akira":  "'{exec_p}' --encryption_path='{path}' --encryption_percent=100",
    "Monti":  "'{exec_p}' --path '{path}'",
}

PROBE_ROOT = "/home/nattatiya/work/strace_probe"  # workdir แยกจาก dataset จริง


# ---------------------------------------------------------------------------
# SSH helpers
# ---------------------------------------------------------------------------
def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(config.SSH_HOST, port=config.SSH_PORT, username=config.SSH_USER,
              password=config.SSH_PASS, timeout=20, banner_timeout=20,
              look_for_keys=False, allow_agent=False)
    return c


def run(c, cmd, timeout=120):
    """รันคำสั่ง blocking, คืน (exit_status, stdout_str, stderr_str)."""
    _, out, err = c.exec_command(cmd, timeout=timeout, get_pty=False)
    o = out.read().decode(errors="replace")
    e = err.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    return rc, o.strip(), e.strip()


def sudo(pw_cmd):
    """ห่อคำสั่งด้วย sudo -S -p '' (ป้อนรหัสผ่านทาง stdin, ไม่โชว์ prompt)."""
    return f"echo '{config.SSH_PASS}' | sudo -S -p '' {pw_cmd}"


def restore_snapshot():
    """restore VirtualBox snapshot บน host (Windows) ก่อนเริ่ม — ให้ VM สะอาด."""
    print(f"[*] Restore snapshot: {config.VM_NAME} <- {config.SNAPSHOT_NAME}")
    subprocess.run(["VBoxManage", "controlvm", config.VM_NAME, "poweroff"],
                   capture_output=True)
    time.sleep(3)
    subprocess.run(["VBoxManage", "snapshot", config.VM_NAME, "restore", config.SNAPSHOT_NAME],
                   capture_output=True)
    subprocess.run(["VBoxManage", "startvm", config.VM_NAME, "--type", "headless"],
                   capture_output=True)
    print("    ...booting, รอ 25 วินาที")
    time.sleep(25)


# ---------------------------------------------------------------------------
# probe หนึ่ง hash
# ---------------------------------------------------------------------------
def probe_one(c, family, full_hash, n_files, file_kib, run_timeout, outdir, cli_override=None):
    short = full_hash[:12]
    print(f"\n{'='*70}\n[HASH] {family} / {short}\n{'='*70}")

    zip_path = f"{config.VM_RW_BASE}/{family}/{full_hash}.zip"
    work = f"{PROBE_ROOT}/{short}"
    target = f"{work}/target"
    strace_log = f"{work}/strace.log"
    stdout_log = f"{work}/mw_stdout.log"

    # 0) เช็ค disk root ก่อน (root /dev/sda3 13GB เคยเต็มแล้ว SFTP fail เงียบ)
    _, dfout, _ = run(c, "df -h / | tail -1")
    print(f"    [disk] / = {dfout}")

    # 1) เช็ค zip
    rc, res, _ = run(c, f"[ -f '{zip_path}' ] && echo FOUND || echo MISSING")
    if res != "FOUND":
        print(f"    [✘] ไม่พบ zip: {zip_path} — ข้าม")
        return {"hash": short, "family": family, "verdict": "ZIP_MISSING"}

    # 2) เตรียม workdir + แตก zip
    run(c, sudo(f"rm -rf '{work}'"))
    run(c, f"mkdir -p '{target}'")
    rc, o7z, e7z = run(c, f"7z x -p{config.UNZIP_PASS} -o'{work}' -y '{zip_path}'", timeout=180)
    if rc != 0:
        print(f"    [✘] 7z ล้มเหลว (rc={rc}): {e7z or o7z}")
        return {"hash": short, "family": family, "verdict": "UNZIP_FAIL"}

    # 3) หา binary (เลียนแบบ orchestrator: ตัด .txt/.md ทิ้ง)
    rc, exec_p, _ = run(c, f"find '{work}' -type f ! -name '*.txt' ! -name '*.md' ! -name 'strace.log' ! -name 'mw_stdout.log' | head -n1")
    if not exec_p:
        print("    [✘] หา binary ไม่เจอหลังแตก zip")
        return {"hash": short, "family": family, "verdict": "NO_BINARY"}
    exec_name = os.path.basename(exec_p)
    run(c, sudo(f"chmod 777 '{exec_p}'"))
    print(f"    [bin] {exec_name}")

    # 4) สร้าง dummy test files (มี content จริงให้เข้ารหัส)
    run(c, f"rm -rf '{target}' && mkdir -p '{target}'")
    mk = (f"for i in $(seq 1 {n_files}); do "
          f"head -c {file_kib * 1024} /dev/urandom > '{target}'/testfile_$i.bin; done")
    run(c, mk)
    _, before, _ = run(c, f"ls -1 '{target}' | sort")
    n_before = len([x for x in before.splitlines() if x.strip()])
    # md5 ก่อน (basename -> hash) เพื่อพิสูจน์ระดับ content ว่า rewrite จริงหรือ rename เฉย ๆ
    _, md5b, _ = run(c, f"md5sum '{target}'/*.bin 2>/dev/null")
    before_map = {}
    for ln in md5b.splitlines():
        p = ln.split()
        if len(p) == 2:
            before_map[os.path.basename(p[1])] = p[0]
    print(f"    [target] สร้าง {n_before} dummy files ({file_kib} KiB) ที่ {target}")

    # 5) รัน strace -f ใต้ sudo, background (setsid + fd redirect ครบ 3 ตัว
    #    — กัน paramiko ค้างรอ channel EOF), เขียน trace ลง strace_log
    tmpl = cli_override or FAMILY_CLI.get(family, "'{exec_p}' '{path}'")
    cli = tmpl.format(exec_p=exec_p, path=target)
    launch_inner = (
        f"setsid strace -f -T -e trace={STRACE_TRACE} -o '{strace_log}' "
        f"{cli} < /dev/null > '{stdout_log}' 2>&1 &"
    )
    launch = sudo(f"sh -c \"{launch_inner}\"")
    print(f"    [run] strace -f ... {exec_name} {target}")
    run(c, launch, timeout=30)

    # 6) poll: รอจนกว่า 'strace ตัวนี้' จะจบเอง = ทุก process/thread ที่มัน -f follow จบหมด+flush แล้ว.
    #    เดิม poll เฉพาะ pgrep exec_name -> พลาด worker child/thread ที่ cmdline ต่าง (Akira 14 threads +
    #    child exec ที่ fail exit=127) เห็น 'หาย' ก่อนเวลา แล้วฆ่า strace ตัด log กลาง pwritev (718d6f18
    #    ได้ 7/9). strace มีชีวิตตราบใดที่ยังมี proc/thread ที่ follow มีชีวิต -> เป็นสัญญาณ 'จบจริง' ที่แม่นกว่า.
    t0 = time.time()
    reason = "timeout"
    while time.time() - t0 < run_timeout:
        time.sleep(3)
        # (a) strace จบเอง = traced tree จบหมด+flush แล้ว (จบสมบูรณ์)
        _, sp, _ = run(c, f"pgrep -af strace | grep -F '{strace_log}' || true")
        if not sp.strip():
            reason = "strace-exit"
            break
        # (b) early-stop: ไฟล์ทดสอบถูก rename/เข้ารหัสครบแล้ว (malware อาจ beacon/ค้างต่อไม่ยอม exit)
        #     นับเฉพาะ testfile_* ที่ไม่ลงท้าย .bin แล้ว = ถูกประมวลผลแล้ว (ไม่ปน ransom-note)
        _, enc, _ = run(c, f"ls -1 '{target}' 2>/dev/null | grep '^testfile_' | grep -vc '\\.bin$' || true")
        if enc.strip().isdigit() and int(enc.strip()) >= n_before:
            reason = "all-encrypted"
            time.sleep(3)           # grace ให้ pwritev/rename + note ไฟล์สุดท้ายเสร็จ
            break
    elapsed = round(time.time() - t0, 1)
    if reason != "strace-exit":     # malware ยังไม่จบเอง -> kill malware ก่อน ให้ strace เห็น child ตาย → flush+exit
        run(c, sudo(f"pkill -9 -f '{exec_name}'"))
        time.sleep(3)               # ไม่ฆ่า strace ตรง ๆ ก่อน กัน log ขาด (ให้มัน flush ตอน tracee ตาย)
        run(c, sudo(f"pkill -9 -f 'strace.*{short}' || true"))
    time.sleep(2)                   # grace ก่อนดึง log
    print(f"    [done] elapsed ~{elapsed}s ({reason})")

    # 7) after-state: ไฟล์ถูก rename/เข้ารหัสหรือยัง
    _, after, _ = run(c, f"ls -1 '{target}' | sort")
    after_files = [x for x in after.splitlines() if x.strip()]
    # หลักฐานว่าเข้ารหัสจริง: ไฟล์ที่นามสกุลไม่ใช่ .bin ล้วน = ถูกเติมนามสกุล ransom
    n_ext = sum(1 for f in after_files if not f.endswith(".bin"))

    # 7b) md5 content-proof: encrypted file (basename ขึ้นต้นด้วย original) เทียบ md5 เดิม
    #     md5 ต่าง = content ถูก rewrite จริง; md5 เท่าเดิม = rename ล้วน
    same, diff = 0, 0
    enc_names = [f for f in after_files if not f.endswith(".bin")]
    if enc_names and before_map:
        _, md5a, _ = run(c, f"md5sum " + " ".join(f"'{target}/{f}'" for f in enc_names) + " 2>/dev/null")
        after_map = {}
        for ln in md5a.splitlines():
            p = ln.split()
            if len(p) == 2:
                after_map[os.path.basename(p[1])] = p[0]
        for name, h in after_map.items():
            orig = next((o for o in before_map if name.startswith(o) and name != o), None)
            if orig:
                if before_map[orig] == h:
                    same += 1
                else:
                    diff += 1

    # 8) ดึง strace log กลับมาที่ host แล้ว parse
    os.makedirs(outdir, exist_ok=True)
    local_log = os.path.join(outdir, f"strace_probe_{short}.log")
    try:
        sftp = c.open_sftp()
        sftp.get(strace_log, local_log)
        sftp.close()
    except Exception as ex:
        print(f"    [✘] ดึง strace log ไม่ได้: {ex}")
        return {"hash": short, "family": family, "verdict": "LOG_PULL_FAIL"}

    counts, wbytes, ok = parse_syscalls(local_log)
    verdict = decide(counts, wbytes, ok, n_ext, len(after_files), md5_same=same, md5_diff=diff)
    print(f"    [log]  {local_log}")
    print(f"    [count] " + "  ".join(f"{k}={counts[k]}" for k in
                                      ["write", "pwrite64", "pwritev", "pwritev2", "writev",
                                       "io_uring_enter", "mmap", "msync", "rename", "renameat2"]))
    print(f"    [ok]   rename_ok={ok['rename_ok']} / {counts['rename']+counts['renameat']+counts['renameat2']} tries")
    print(f"    [bytes] " + "  ".join(f"{k}={wbytes[k]:,}" for k in WRITE_FAMILY))
    print(f"    [files] {len(after_files)} ไฟล์, เติมนามสกุลใหม่ {n_ext} ไฟล์")
    content = ("RENAME-ONLY" if (diff == 0 and same > 0) else
               "CONTENT REWRITTEN" if diff > 0 else "n/a")
    print(f"    [content] md5 เดิม={same}  md5 เปลี่ยน={diff}  -> {content}")
    print(f"    [VERDICT] {verdict}")

    return {
        "hash": short, "family": family, "binary": exec_name,
        "counts": counts, "wbytes": wbytes, "rename_ok": ok["rename_ok"],
        "n_files_after": len(after_files), "md5_same": same, "md5_diff": diff,
        "n_ext_changed": n_ext, "elapsed_s": elapsed,
        "verdict": verdict, "log": local_log,
    }


def parse_syscalls(path):
    """คืน (counts, wbytes, ok): counts=จำนวนครั้ง, wbytes=ไบต์ที่เขียนสำเร็จ,
    ok={'rename_ok':N} = จำนวน rename ที่ 'สำเร็จ' (= 0, ไม่ใช่ EPERM/ENOENT).

    การนับ rename สำเร็จสำคัญมาก: ransomware แบบ rename-based ที่วิ่งชน /sys จะได้
    rename EPERM เป็นร้อย ๆ แต่ 0 สำเร็จ = ไม่ได้เข้ารหัสไฟล์จริง -> ห้ามสรุป verdict.

    จัดการ strace -f interleaved (unfinished/resumed): นับ count ที่ entry เท่านั้น,
    บวก bytes จากทั้ง complete และ resumed line.
    """
    counts = {s: 0 for s in SYSCALLS_ORDERED}
    wbytes = {s: 0 for s in WRITE_FAMILY}
    ok = {"rename_ok": 0}
    _RENAMES = ("rename", "renameat", "renameat2")

    def ret_bytes(line):
        m = _RET_RE.findall(line)          # return value = '= N' ตัวสุดท้าย
        if not m:
            return None
        try:
            return int(m[-1])
        except ValueError:
            return None

    with open(path, "r", errors="replace") as f:
        for line in f:
            resumed = _RESUMED_RE.search(line)
            if resumed:
                name = resumed.group(1)
                if name in wbytes:
                    n = ret_bytes(line)
                    if n and n > 0:
                        wbytes[name] += n
                if name in _RENAMES and re.search(r"\)\s*=\s*0(\s|$)", line):
                    ok["rename_ok"] += 1
                continue
            m = _ENTER_RE.search(line)
            if not m:
                continue
            name = m.group(1)
            counts[name] += 1
            if name in wbytes and "<unfinished" not in line:
                n = ret_bytes(line)
                if n and n > 0:
                    wbytes[name] += n
            # rename สำเร็จ (= 0) นับที่บรรทัด complete เท่านั้น (unfinished จะไปนับที่ resumed)
            if name in _RENAMES and "<unfinished" not in line and re.search(r"\)\s*=\s*0(\s|$)", line):
                ok["rename_ok"] += 1
    return counts, wbytes, ok


def decide(counts, wbytes, ok, n_ext_changed, n_files_after, md5_same=0, md5_diff=0):
    """สรุป verdict. GATE ก่อน: ต้องมีหลักฐานว่า 'เข้ารหัสไฟล์จริง' (ไฟล์ target เปลี่ยน
    นามสกุล หรือ rename สำเร็จ ≥1) มิฉะนั้นสรุปไม่ได้ — writev/write เดี่ยว ๆ มักเป็น
    ransom-note ไม่ใช่ payload (บทเรียนจาก Guunra 2026-07-10: 267 rename EPERM บน /sys,
    0 สำเร็จ, มี writev 1 ครั้ง = ransom note; verdict ต้องเป็น INCONCLUSIVE ไม่ใช่ VECTORED_IO).

    ผ่าน gate แล้วจึงตัดสินช่องทาง content จาก 'สัดส่วนไบต์' (Akira: pwritev payload +
    write ransom-note 2.7KB -> byte-share ชี้ pwritev ถูกต้อง).
    """
    vec_b = sum(wbytes[s] for s in VECTORED)
    plain_b = sum(wbytes[s] for s in PLAIN_W)
    total_b = vec_b + plain_b
    uring = counts["io_uring_enter"]
    msync = counts["msync"]
    rename_ok = ok["rename_ok"]
    rename_try = counts["rename"] + counts["renameat"] + counts["renameat2"]

    # ---- GATE: มีหลักฐานว่าเข้ารหัสไฟล์จริงไหม ----
    encrypted = (n_ext_changed > 0) or (rename_ok > 0)
    if not encrypted:
        return (f"INCONCLUSIVE — ไม่พบการเข้ารหัสไฟล์จริง "
                f"(rename_ok=0/{rename_try} tries, files_changed={n_ext_changed}, "
                f"write_bytes={total_b}, io_uring={uring}). "
                f"ตรวจ log: อาจ ignore path / ถูก SIGSTOP / CLI ผิด")

    # ---- md5 GROUND TRUTH override: ถ้ามีหลักฐาน md5 และ content ไม่เปลี่ยนเลย ----
    #      -> rename ล้วน แน่นอน (เช่น Akira Variant D บน Linux: ESXi-only, rename แต่ไม่เข้ารหัส).
    #      ต้อง override เพราะ writev/write ที่เหลือคือ ransom-note ไม่ใช่ content.
    md5_total = md5_same + md5_diff
    if md5_total > 0 and md5_diff == 0:
        return (f"RENAME_ONLY (md5 unchanged {md5_same}/{md5_total} — content ไม่ถูกเข้ารหัส; "
                f"rename_ok={rename_ok} เห็นผ่าน vfs_rename, แต่ไม่ใช่ vectored-write blind spot)")

    # ---- ผ่าน gate: จัดประเภทช่องทาง content ----
    # io_uring โดยไม่มี vfs write bytes
    if uring > 0 and total_b == 0:
        return f"IO_URING (blind spot — io_uring_enter={uring}, rename_ok={rename_ok}, ไม่มี vfs write bytes)"

    # มี write bytes -> สัดส่วนไบต์
    if total_b > 0:
        vec_share = vec_b / total_b
        note = f"[vectored={vec_b:,}B plain={plain_b:,}B share={vec_share:.1%} rename_ok={rename_ok}]"
        if vec_share >= 0.95:
            return f"VECTORED_IO {note} — ยืนยันข้ออ้าง §4.5.2 (plain write() = ransom-note)"
        if vec_share <= 0.05:
            return f"SENSOR_VISIBLE {note} — content เขียนผ่าน write/pwrite64, sensor เห็นได้"
        return f"MIXED {note} — payload ปนสองช่องทาง, ดู log ประกอบ"

    # ไม่มี write bytes แต่มี rename สำเร็จ
    if msync > 0:
        return f"MMAP (blind spot — msync={msync}, rename_ok={rename_ok}, content ผ่าน mmap)"
    return (f"RENAME_ONLY (rename_ok={rename_ok}, content ไม่ถูก rewrite ผ่าน write syscall; "
            f"แต่ vfs_rename ถูก hook -> sensor เห็น = ไม่ใช่ blind spot)")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="strace ground-truth probe for sensor blind-spot (§4.5.2)")
    ap.add_argument("--family", default="Guunra")
    ap.add_argument("--hashes", default="",
                    help="comma-separated hash (full หรือ prefix). ว่าง = ใช้ DEFAULT_HASHES ของ family")
    ap.add_argument("--targets", type=int, default=20, help="จำนวน dummy files")
    ap.add_argument("--file-kib", type=int, default=64, help="ขนาดต่อ dummy file (KiB)")
    ap.add_argument("--timeout", type=int, default=180, help="วินาทีสูงสุดต่อ hash")
    ap.add_argument("--restore-snapshot", action="store_true",
                    help="restore VirtualBox snapshot ก่อนเริ่ม (VBoxManage บน host)")
    ap.add_argument("--cli", default="",
                    help="override CLI template (ใช้ {exec_p} {path}) — เช่น Akira 0ee1d284 ที่ใช้ --path --id")
    ap.add_argument("--outdir", default="results/vm_test")
    args = ap.parse_args()

    # เลือก hashes
    if args.hashes.strip():
        wanted = [h.strip() for h in args.hashes.split(",") if h.strip()]
        # ขยาย prefix -> full ถ้าตรงกับ DEFAULT
        full = []
        pool = DEFAULT_HASHES.get(args.family, [])
        for w in wanted:
            match = next((p for p in pool if p.startswith(w)), None)
            full.append(match or w)
        hashes = full
    else:
        hashes = DEFAULT_HASHES.get(args.family)
        if not hashes:
            sys.exit(f"[✘] ไม่มี default hashes ของ {args.family} — ระบุ --hashes")

    print(f"[*] Probe {args.family}: {len(hashes)} hash(es)")
    print(f"[*] target={args.targets} files x {args.file_kib} KiB, timeout={args.timeout}s/hash")

    if args.restore_snapshot:
        restore_snapshot()

    c = connect()
    print(f"[✓] SSH {config.SSH_USER}@{config.SSH_HOST}:{config.SSH_PORT}")
    results = []
    cli_override = args.cli.strip() or None
    try:
        for h in hashes:
            results.append(
                probe_one(c, args.family, h, args.targets, args.file_kib, args.timeout,
                          args.outdir, cli_override=cli_override)
            )
    finally:
        c.close()

    # สรุปตาราง
    print(f"\n{'='*70}\nSUMMARY — {args.family}  ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n{'='*70}")
    for r in results:
        print(f"  {r['hash']:<14} {r.get('verdict','?')}")
    print("\nCite ในวิทยานิพนธ์ได้ต่อเมื่อ verdict = VECTORED_IO / IO_URING / MMAP")
    print("ถ้าได้ RENAME_ONLY หรือ SENSOR_VISIBLE -> ต้องแก้ถ้อยคำ §4.5.2")


if __name__ == "__main__":
    main()
