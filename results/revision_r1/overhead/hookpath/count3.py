from bcc import BPF
import subprocess, time, collections

# Reviewer 2.4 follow-up: does a single hook point (rw_verify_area or
# security_file_permission) close the gap that vfs_write/vfs_read leave open?
# Also test io_uring coverage, which neither the original study nor R2.4's
# discussion considered.
funcs = ["vfs_write", "vfs_read", "vfs_writev", "vfs_readv",
         "rw_verify_area", "security_file_permission",
         "do_splice_direct", "vfs_iter_write", "vfs_iter_read",
         "vfs_copy_file_range"]

txt = '''
#include <uapi/linux/ptrace.h>
struct key_t { char comm[16]; u32 f; };
BPF_HASH(cnt, struct key_t, u64);
static int bump(u32 f){
  struct key_t k={};
  bpf_get_current_comm(&k.comm,sizeof(k.comm));
  int is_vt = (k.comm[0]=='v'&&k.comm[1]=='t'&&k.comm[2]=='_');
  int is_fio = (k.comm[0]=='f'&&k.comm[1]=='i'&&k.comm[2]=='o');
  if(!is_vt && !is_fio) return 0;
  k.f=f; cnt.increment(k); return 0;
}
'''
for i, f in enumerate(funcs):
    txt += "int h%d(struct pt_regs*ctx){return bump(%d);}\n" % (i, i)

b = BPF(text=txt)
attached = []
for i, f in enumerate(funcs):
    try:
        b.attach_kprobe(event=f, fn_name="h%d" % i)
        attached.append(f)
    except Exception:
        print("ATTACH_FAIL", f)
time.sleep(1)

N = 100
modes_vt1 = ["write", "pwrite", "writev", "pwritev", "pwritev2", "read", "readv", "preadv"]
modes_vt2 = ["cfr", "sendfile", "mmap", "odirect"]

for m in modes_vt1:
    subprocess.run(["/root/overhead/hookpath/vt", m, str(N)], check=True)
for m in modes_vt2:
    subprocess.run(["/root/overhead/hookpath/vt2", m, str(N)], check=True)

# io_uring, via fio, matched to the same N*4KB write volume as the other modes
fio_file = "/root/overhead/hookpath/iouring_test.bin"
subprocess.run([
    "fio", "--name=iouring_write", "--ioengine=io_uring",
    "--rw=write", "--bs=4k", "--size=%dk" % (N * 4),
    "--filename=%s" % fio_file, "--direct=0", "--numjobs=1",
    "--iodepth=1", "--thread", "--minimal"
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

time.sleep(1)
res = collections.defaultdict(dict)
for k, v in b["cnt"].items():
    res[k.comm.decode(errors="replace")][funcs[k.f]] = v.value

print("Attached probes:", attached)
print("N per mode =", N)
header = "%-14s" % "mode" + "".join("%22s" % f for f in funcs)
print(header)
for m in modes_vt1 + modes_vt2:
    r = res.get("vt_" + m, {})
    print("%-14s" % m + "".join("%22d" % r.get(f, 0) for f in funcs))
# fio's comm is just "fio" (or truncated); print whatever matched
for comm, r in res.items():
    if comm.startswith("fio"):
        print("%-14s" % ("iouring(" + comm + ")") + "".join("%22d" % r.get(f, 0) for f in funcs))
