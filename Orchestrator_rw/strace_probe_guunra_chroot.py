#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
strace_probe_guunra_chroot.py — Definitive capture: จับ Guunra เข้ารหัส "ไฟล์จริง"
ใน chroot jail เพื่อตอบว่ามัน rewrite content ผ่าน pwritev/write หรือเป็น rename ล้วน.

ทำไม chroot: จากรอบ 2026-07-10 Guunra ไม่สน path arg, เดินจาก '/' แล้วชน /sys (EPERM
รัว ๆ) โดน SIGSTOP ก่อนถึงไฟล์จริง -> จับ content mechanism ไม่ได้. chroot jail สร้าง
'/' ปลอมที่มีแต่ไฟล์ทดสอบของเรา + /dev ขั้นต่ำ; Guunra เดิน '/' = jail เจอไฟล์เราทันที
โดยแตะระบบจริงไม่ได้ (contained) และไม่มี /sys ให้ EPERM.

ผลที่ต้องการอ่าน (ใช้ decide() เดิม, gate = rename สำเร็จ ≥1):
  - rename_ok>0 + pwritev bytes  -> VECTORED_IO  (rewrite content ผ่าน pwritev)
  - rename_ok>0 + write bytes    -> SENSOR_VISIBLE
  - rename_ok>0 + 0 write bytes  -> RENAME_ONLY   (ไม่ rewrite content; sensor เห็นผ่าน vfs_rename)

รัน: python Orchestrator_rw/strace_probe_guunra_chroot.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import config                                   # noqa: E402
import strace_probe_blind_spot as P             # noqa: E402  (reuse connect/run/sudo/parse/decide)

GUUNRA = {
    "75cb7eb7": "75cb7eb79a5fa0d388547520c6c452c700d38659080be074d70395729a0b578e",
    "5677dfad": "5677dfad26045e271272bc98be2fd24e2f6d13737850ab1d9857fd58de05e9f9",
}
FAMILY = "Guunra"
STAGE = "/home/nattatiya/work/gstage"          # ที่แตะ zip / หา binary (นอก jail)


def probe(c, short, full_hash, outdir):
    jail = f"/home/nattatiya/work/gjail_{short}"
    log = f"/home/nattatiya/work/gjail_{short}.strace"   # -o อยู่นอก jail (strace ทำงานใน root จริง)
    out = f"/home/nattatiya/work/gjail_{short}.stdout"
    print(f"\n{'='*70}\n[CHROOT] {FAMILY}/{short}\n{'='*70}")

    # 1) แตก zip หา binary (workdir แยกนอก jail)
    zip_path = f"{config.VM_RW_BASE}/{FAMILY}/{full_hash}.zip"
    P.run(c, P.sudo(f"rm -rf '{STAGE}' '{jail}'"))
    P.run(c, f"mkdir -p '{STAGE}'")
    rc, _, e = P.run(c, f"7z x -p{config.UNZIP_PASS} -o'{STAGE}' -y '{zip_path}'", timeout=120)
    rc, exec_p, _ = P.run(c, f"find '{STAGE}' -type f ! -name '*.txt' ! -name '*.md' | head -n1")
    if not exec_p:
        print("    [✘] หา binary ไม่เจอ"); return {"hash": short, "verdict": "NO_BINARY"}
    print(f"    [bin] {os.path.basename(exec_p)}")

    # 2) สร้าง jail: '/', /data, /docs, /home/victim + /dev ขั้นต่ำ + คัดลอก binary เข้า jail
    setup = "; ".join([
        f"mkdir -p '{jail}/data' '{jail}/docs' '{jail}/home/victim' '{jail}/dev'",
        f"cp '{exec_p}' '{jail}/mal.elf'",
        f"chmod 777 '{jail}/mal.elf'",
        # device nodes (mknod ต้อง root) — เผื่อ Guunra ต้องการ /dev/urandom สร้างคีย์
        f"mknod '{jail}/dev/urandom' c 1 9",
        f"mknod '{jail}/dev/random' c 1 8",
        f"mknod '{jail}/dev/null' c 1 3",
        f"mknod '{jail}/dev/zero' c 1 5",
        f"chmod 666 '{jail}/dev/'*",
    ])
    P.run(c, P.sudo(f"sh -c \"{setup}\""))
    # 3) ไฟล์ทดสอบ 'ของจริง' (content สุ่ม) หลายจุด หลายนามสกุล
    #    สร้างทีละไฟล์ด้วย single-quote sh -c (ไม่ซ้อน quote) เพื่อความชัวร์
    dirs = [jail, f"{jail}/data", f"{jail}/docs", f"{jail}/home/victim"]
    exts = ["txt", "doc", "pdf", "bin", "jpg"]
    paths = [f"{d}/sample_{e}.{e}" for d in dirs for e in exts]
    mk = "; ".join(f"head -c 32768 /dev/urandom > {p}" for p in paths)
    P.run(c, P.sudo(f"sh -c '{mk}'"))
    # md5 ก่อน (พิสูจน์ระดับ content: rename-only -> md5 ไม่เปลี่ยน)
    _, md5_before, _ = P.run(c, P.sudo(f"md5sum {' '.join(paths)} 2>/dev/null"))
    before_map = {}
    for ln in md5_before.splitlines():
        parts = ln.split()
        if len(parts) == 2:
            before_map[os.path.basename(parts[1])] = parts[0]
    _, before, _ = P.run(c, P.sudo(f"find '{jail}' -type f ! -name mal.elf ! -path '*/dev/*' | wc -l"))
    print(f"    [jail] {before.strip()} ไฟล์ทดสอบ ที่ {jail}")

    # 4) รัน strace + chroot (มัลแวร์เห็น jail เป็น '/'), background, contained
    inner = (f"setsid strace -f -T -e trace={P.STRACE_TRACE} -o '{log}' "
             f"chroot '{jail}' /mal.elf /data < /dev/null > '{out}' 2>&1 &")
    P.run(c, P.sudo(f"sh -c \"{inner}\""), timeout=30)
    print("    [run] chroot jail /mal.elf ...")

    # 5) poll จนจบ (contained; ปล่อยจบเองได้) หรือ timeout 60s
    t0 = time.time()
    while time.time() - t0 < 60:
        time.sleep(3)
        _, pids, _ = P.run(c, "pgrep -af 'mal.elf|chroot' | grep -v -E 'strace|sudo|sh -c|pgrep|grep' || true")
        if not pids.strip():
            break
    P.run(c, P.sudo("pkill -9 -f mal.elf || true; pkill -9 -f 'chroot .*mal.elf' || true; pkill -9 -f strace || true"))
    time.sleep(2)
    print(f"    [done] elapsed ~{round(time.time()-t0,1)}s")

    # 6) after-state ใน jail: ไฟล์ถูกเข้ารหัสจริงไหม
    _, enc, _ = P.run(c, P.sudo(f"find '{jail}' -name '*.ENCRT' ! -path '*/dev/*' 2>/dev/null"))
    enc_files = [x for x in enc.splitlines() if x.strip()]
    n_ext = len(enc_files)
    print(f"    [encrypted] {n_ext} ไฟล์ .ENCRT ใน jail")

    # 6b) พิสูจน์ระดับ content: md5 หลัง vs ก่อน (ตัด .ENCRT ออกให้ตรง basename เดิม)
    #     md5 เท่าเดิม = RENAME ล้วน (content ไม่ถูกเข้ารหัส); md5 ต่าง = content ถูก rewrite
    same, diff = 0, 0
    if enc_files:
        _, md5_after, _ = P.run(c, P.sudo(f"md5sum {' '.join(enc_files)} 2>/dev/null"))
        for ln in md5_after.splitlines():
            parts = ln.split()
            if len(parts) != 2:
                continue
            orig = os.path.basename(parts[1])
            if orig.endswith(".ENCRT"):
                orig = orig[:-len(".ENCRT")]
            b = before_map.get(orig)
            if b is None:
                continue
            if b == parts[0]:
                same += 1
            else:
                diff += 1
        print(f"    [content] md5 เดิม(rename-only)={same}  md5 เปลี่ยน(encrypted)={diff}  "
              f"-> {'RENAME-ONLY (content ไม่ถูกเข้ารหัส)' if diff==0 and same>0 else 'CONTENT REWRITTEN' if diff>0 else 'n/a'}")

    # 7) pull log + parse + verdict (reuse validated logic)
    os.makedirs(outdir, exist_ok=True)
    local = os.path.join(outdir, f"strace_chroot_{short}.log")
    try:
        sftp = c.open_sftp(); sftp.get(log, local); sftp.close()
    except Exception as ex:
        print(f"    [✘] pull log fail: {ex}"); return {"hash": short, "verdict": "LOG_FAIL"}
    counts, wbytes, ok = P.parse_syscalls(local)
    verdict = P.decide(counts, wbytes, ok, n_ext, int(before.strip() or 0),
                       md5_same=same, md5_diff=diff)
    print(f"    [count] pwritev={counts['pwritev']} writev={counts['writev']} write={counts['write']} "
          f"pwrite64={counts['pwrite64']} mmap={counts['mmap']} msync={counts['msync']}")
    print(f"    [ok]   rename_ok={ok['rename_ok']} / {counts['rename']+counts['renameat']+counts['renameat2']} tries")
    print(f"    [bytes] vectored={sum(wbytes[s] for s in P.VECTORED):,}B  plain={sum(wbytes[s] for s in P.PLAIN_W):,}B")
    print(f"    [VERDICT] {verdict}")

    # cleanup jail (contained garbage)
    P.run(c, P.sudo(f"rm -rf '{jail}' '{STAGE}' '{log}' '{out}'"))
    return {"hash": short, "binary": os.path.basename(exec_p), "n_ext": n_ext,
            "rename_ok": ok["rename_ok"], "counts": counts, "wbytes": wbytes,
            "verdict": verdict, "log": local}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Guunra chroot content-mechanism capture")
    ap.add_argument("--hashes", default="", help="comma-separated full hashes (ว่าง = 2 ตัว enabled)")
    args = ap.parse_args()
    outdir = "results/vm_test"
    if args.hashes.strip():
        targets = [(h.strip()[:12], h.strip()) for h in args.hashes.split(",") if h.strip()]
    else:
        targets = list(GUUNRA.items())
    c = P.connect()
    print(f"[✓] SSH {config.SSH_USER}@{config.SSH_HOST}:{config.SSH_PORT}")
    results = []
    try:
        for short, full in targets:
            results.append(probe(c, short, full, outdir))
    finally:
        c.close()
    print(f"\n{'='*70}\nSUMMARY — Guunra chroot capture\n{'='*70}")
    for r in results:
        print(f"  {r['hash']:<10} enc={r.get('n_ext','?')} rename_ok={r.get('rename_ok','?')}  {r.get('verdict','?')}")


if __name__ == "__main__":
    main()
