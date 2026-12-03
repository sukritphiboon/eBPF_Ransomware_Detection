from bcc import BPF
import time
import os
import sys
import signal

# --- CONFIGURATION ---
LOG_FILE = "/var/log/sensor_logs/raw_data.bin"
SENSOR_PID = os.getpid()

# รายชื่อโปรเซสที่กวนข้อมูลแบบไร้ประโยชน์ (System Noise ที่ไม่ต้องการ)
BLACKLIST_PROCESSES = [b"gnome-shell", b"Xorg", b"vboxguest", b"VBoxService", b"sshd", b"sftp-server", b"systemd"]

bpf_text = """
// ================================================================
// --- [BUG FIX FOR UBUNTU 24.04 / KERNEL 6.8+] ---
struct bpf_wq { void *ptr; };
#ifndef BPF_LOAD_ACQ
#define BPF_LOAD_ACQ 1
#endif
#ifndef BPF_STORE_REL
#define BPF_STORE_REL 2
#endif
// ================================================================

#include <uapi/linux/ptrace.h>
#include <linux/fs.h>
#include <linux/sched.h>
#include <linux/dcache.h>

struct data_t {
    u32 pid;
    u32 ppid;
    u64 ts;
    u64 offset;
    u64 size;
    u32 opcode; 
    char comm[16];
    
    // เก็บชื่อ Hardware Disk (เช่น nvme0n1)
    char disk_name[32]; 
    
    // โครงสร้างไต่ระดับโฟลเดอร์ขยายเป็น 7 ชั้น
    char d0[64]; 
    char d1[32]; 
    char d2[32]; 
    char d3[32]; 
    char d4[32]; 
    char d5[32]; 
    char d6[32]; 
    
    char old_d0[64]; 
};

BPF_PERCPU_ARRAY(data_buffer, struct data_t, 1);
BPF_PERF_OUTPUT(events);

static __always_inline struct data_t* get_data_buf() {
    u32 zero = 0;
    return data_buffer.lookup(&zero);
}

// ไต่โครงสร้างโฟลเดอร์ขึ้นไป 7 ชั้น
static __always_inline void get_path_from_dentry(struct dentry *de, struct data_t *data) {
    struct qstr d_name;
    
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d0, sizeof(data->d0), d_name.name);
    
    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d1, sizeof(data->d1), d_name.name);

    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d2, sizeof(data->d2), d_name.name);

    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d3, sizeof(data->d3), d_name.name);

    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d4, sizeof(data->d4), d_name.name);
    
    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d5, sizeof(data->d5), d_name.name);

    bpf_probe_read_kernel(&de, sizeof(de), &de->d_parent);
    bpf_probe_read_kernel(&d_name, sizeof(d_name), &de->d_name);
    bpf_probe_read_kernel_str(&data->d6, sizeof(data->d6), d_name.name);
}

static __always_inline void submit_io(struct pt_regs *ctx, struct file *file, size_t count, loff_t *pos, u32 opcode) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID || pid < 100) return;

    struct data_t *data = get_data_buf();
    if (!data) return;

    // Clear buffer
    data->d0[0] = 0; data->d1[0] = 0; data->d2[0] = 0; data->d3[0] = 0; 
    data->d4[0] = 0; data->d5[0] = 0; data->d6[0] = 0; data->old_d0[0] = 0;

    data->ts = bpf_ktime_get_ns();
    data->pid = pid;
    data->size = count;
    data->opcode = opcode;
    
    // ดึงชื่อ Hardware Disk
    struct inode *inode;
    struct super_block *sb;
    bpf_probe_read_kernel(&inode, sizeof(inode), &file->f_inode);
    bpf_probe_read_kernel(&sb, sizeof(sb), &inode->i_sb);
    bpf_probe_read_kernel_str(&data->disk_name, sizeof(data->disk_name), sb->s_id);

    struct dentry *de;
    bpf_probe_read_kernel(&de, sizeof(de), &file->f_path.dentry);
    if (de) {
        get_path_from_dentry(de, data);
    }

    if (pos) {
        bpf_probe_read_kernel(&data->offset, sizeof(data->offset), pos);
    } else {
        bpf_probe_read_kernel(&data->offset, sizeof(data->offset), &file->f_pos);
    }
    
    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    struct task_struct *parent;
    bpf_probe_read_kernel(&parent, sizeof(parent), &task->real_parent);
    
    bpf_probe_read_kernel(&data->ppid, sizeof(data->ppid), &parent->tgid);
    bpf_get_current_comm(&data->comm, sizeof(data->comm));
    
    events.perf_submit(ctx, data, sizeof(struct data_t));
}

int trace_read(struct pt_regs *ctx, struct file *file, char __user *buf, size_t count, loff_t *pos) {
    submit_io(ctx, file, count, pos, 2); return 0;
}
int trace_write(struct pt_regs *ctx, struct file *file, const char __user *buf, size_t count, loff_t *pos) {
    submit_io(ctx, file, count, pos, 1); return 0;
}

int trace_rename(struct pt_regs *ctx, struct inode *old_dir, struct dentry *old_dentry, struct inode *new_dir, struct dentry *new_dentry) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID) return 0;
    
    struct data_t *data = get_data_buf();
    if (!data) return 0;

    data->d0[0] = 0; data->d1[0] = 0; data->d2[0] = 0; data->d3[0] = 0; 
    data->d4[0] = 0; data->d5[0] = 0; data->d6[0] = 0; data->old_d0[0] = 0;

    data->pid = pid;
    data->opcode = 5; 
    data->ts = bpf_ktime_get_ns();
    
    struct super_block *sb;
    bpf_probe_read_kernel(&sb, sizeof(sb), &new_dir->i_sb);
    bpf_probe_read_kernel_str(&data->disk_name, sizeof(data->disk_name), sb->s_id);
    
    if (new_dentry) {
        get_path_from_dentry(new_dentry, data);
    }
    if (old_dentry) {
        struct qstr d_name;
        bpf_probe_read_kernel(&d_name, sizeof(d_name), &old_dentry->d_name);
        bpf_probe_read_kernel_str(&data->old_d0, sizeof(data->old_d0), d_name.name);
    }
    
    bpf_get_current_comm(&data->comm, sizeof(data->comm));
    events.perf_submit(ctx, data, sizeof(struct data_t));
    return 0;
}
"""

try:
    b = BPF(text=bpf_text.replace("SENSOR_PID", str(SENSOR_PID)))
    b.attach_kprobe(event="vfs_read", fn_name="trace_read")
    b.attach_kprobe(event="vfs_write", fn_name="trace_write")
    b.attach_kprobe(event="vfs_rename", fn_name="trace_rename")
    print(f"[*] Sensor V4.7 (Production Final) ACTIVE (PID: {SENSOR_PID})")
except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

# [SECURITY FIX] ใช้โหมด 'a' (Append) เพื่อรองรับไฟล์ที่ถูกล็อคด้วย chattr +a
# และลบส่วน os.remove() ออก เพราะ Orchestrator จัดการเรื่อง Lifecycle ของไฟล์ให้แล้ว
try:
    log_h = open(LOG_FILE, "a", encoding="utf-8", buffering=65536)
    # เช็คว่าไฟล์ว่างหรือไม่ ถ้าว่างให้เขียน Header
    if log_h.tell() == 0:
        log_h.write("Timestamp,OpCode,Offset,Size,PID,PPID,ProcessName,Path,OldPath,CmdLine\n")
except IOError as e:
    print(f"❌ CRITICAL: Cannot open log file {LOG_FILE}. Error: {e}"); sys.exit(1)

def get_cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b'\x00', b' ').decode('utf-8', 'replace').strip().replace(',', ';')
    except: return ""

def process_event(cpu, data, size):
    event = b["events"].event(data)
    pname = event.comm
    
    if any(p in pname for p in BLACKLIST_PROCESSES): return
    
    disk_name = event.disk_name.decode('utf-8', 'replace').strip()
    
    d0 = event.d0.decode('utf-8', 'replace').strip()
    d1 = event.d1.decode('utf-8', 'replace').strip()
    d2 = event.d2.decode('utf-8', 'replace').strip()
    d3 = event.d3.decode('utf-8', 'replace').strip()
    d4 = event.d4.decode('utf-8', 'replace').strip()
    d5 = event.d5.decode('utf-8', 'replace').strip()
    d6 = event.d6.decode('utf-8', 'replace').strip()
    
    parts = [d6, d5, d4, d3, d2, d1, d0]
    clean_parts = [p for p in parts if p and p != '/']
    rel_path = "/".join(clean_parts)
    
    if not rel_path: return
    
    if "nvme" in disk_name:
        full_path = f"/media/nattatiya/512GB/{rel_path}"
    else:
        full_path = f"/{rel_path}"
    
    # -------------------------------------------------------------
    # [PRODUCTION FILTERING: ควบคุม Noise ให้พอดีกับการเทรน AI]
    is_target_disk = "/media/nattatiya/512GB" in full_path
    if not is_target_disk:
        # ตัดขยะจาก OS ล้วนๆ แต่ปล่อยบางส่วนให้เป็น Noise ธรรมชาติ
        if full_path.startswith('/tmp') or full_path.startswith('/proc') or full_path.startswith('/sys'):
            return 
    # -------------------------------------------------------------
    
    pid = event.pid
    cmd = get_cmdline(pid)
    oldpath = event.old_d0.decode('utf-8', 'replace').strip()
    pname_str = pname.decode('utf-8', 'replace').strip()

    line = f"{event.ts},{event.opcode},{event.offset},{event.size},{pid},{event.ppid},{pname_str},{full_path},{oldpath},{cmd}\n"
    log_h.write(line)

lost_count = 0
def lost_event(lost):
    global lost_count
    lost_count += lost

b["events"].open_perf_buffer(process_event, page_cnt=8192, lost_cb=lost_event)

exiting = False
def signal_handler(signum, frame):
    global exiting
    exiting = True
    print(f"\n[*] Received Signal. Stopping Sensor gracefully...")

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

try:
    while not exiting:
        b.perf_buffer_poll(timeout=100)
except KeyboardInterrupt:
    pass
finally:
    log_h.close()
    if lost_count > 0:
        print(f"[!] WARNING: Lost {lost_count} events due to extreme high I/O load.")
    sys.exit(0)
