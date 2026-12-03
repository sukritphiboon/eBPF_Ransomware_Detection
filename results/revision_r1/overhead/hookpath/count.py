from bcc import BPF
import subprocess, time, collections
funcs=["vfs_write","vfs_read","vfs_writev","vfs_readv","do_iter_readv_writev","vfs_iter_write","vfs_iter_read","do_loop_readv_writev"]
txt='''
#include <uapi/linux/ptrace.h>
struct key_t { char comm[16]; u32 f; };
BPF_HASH(cnt, struct key_t, u64);
static int bump(u32 f){ struct key_t k={}; bpf_get_current_comm(&k.comm,sizeof(k.comm));
 if(k.comm[0]!='v'||k.comm[1]!='t'||k.comm[2]!='_') return 0; k.f=f; cnt.increment(k); return 0;}
'''
for i,f in enumerate(funcs): txt+="int h%d(struct pt_regs*ctx){return bump(%d);}\n"%(i,i)
b=BPF(text=txt)
for i,f in enumerate(funcs):
    try: b.attach_kprobe(event=f,fn_name="h%d"%i)
    except Exception as e: print("ATTACH_FAIL",f,e)
time.sleep(1)
N=100
modes=["write","pwrite","writev","pwritev","pwritev2","read","readv","preadv"]
for m in modes: subprocess.run(["/root/overhead/hookpath/vt",m,str(N)],check=True)
time.sleep(1)
res=collections.defaultdict(dict)
for k,v in b["cnt"].items(): res[k.comm.decode()][funcs[k.f]]=v.value
print("N per mode =",N)
print("%-12s"%"mode"+"".join("%22s"%f for f in funcs))
for m in modes:
    r=res.get("vt_"+m,{}); print("%-12s"%m+"".join("%22d"%r.get(f,0) for f in funcs))
