# bpf_program.py
# BPF C source for TRACE real-time inference.
# Extracted from Orchestrator_Benign/sensor_full.py with additions:
#   - sched_process_exit tracepoint (opcode=255 sentinel for PID cleanup)
#   - SENSOR_PID placeholder replaced at runtime

# Opcode constants (sensor-level, before model remap)
OPCODE_WRITE  = 1
OPCODE_READ   = 2
OPCODE_RENAME = 5
OPCODE_EXIT   = 255  # sentinel for process exit
OPCODE_NET_CONNECT = 200  # TCP connect
OPCODE_NET_DNS     = 201  # DNS query

BPF_SOURCE = r"""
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
#include <net/sock.h>

struct data_t {
    u32 pid;
    u32 ppid;
    u64 ts;
    u64 offset;
    u64 size;
    u32 opcode;
    char comm[16];
    char disk_name[32];
    // 7-level dentry walk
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
BPF_RINGBUF_OUTPUT(events, __RINGBUF_SIZE__);
BPF_PERCPU_ARRAY(drop_count, u64, 1);
BPF_PERCPU_HASH(drop_by_pid, u32, u64, 1024);

static __always_inline struct data_t* get_data_buf() {
    u32 zero = 0;
    return data_buffer.lookup(&zero);
}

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

// BPF-side comm filter — skip high-volume desktop processes before ringbuf
// This is a performance optimization, NOT a security decision.
// Matches are by prefix (first 8 bytes of comm).
static __always_inline int is_blacklisted_comm(void) {
    char comm[16];
    bpf_get_current_comm(&comm, sizeof(comm));

    // VM/Desktop noise
    if (comm[0]=='g' && comm[1]=='n' && comm[2]=='o' && comm[3]=='m' && comm[4]=='e') return 1; // gnome-*
    if (comm[0]=='g' && comm[1]=='d' && comm[2]=='b' && comm[3]=='u' && comm[4]=='s') return 1; // gdbus
    if (comm[0]=='X' && comm[1]=='o' && comm[2]=='r' && comm[3]=='g') return 1; // Xorg
    if (comm[0]=='V' && comm[1]=='B' && comm[2]=='o' && comm[3]=='x') return 1; // VBox*
    if (comm[0]=='v' && comm[1]=='b' && comm[2]=='o' && comm[3]=='x') return 1; // vbox*
    if (comm[0]=='i' && comm[1]=='b' && comm[2]=='u' && comm[3]=='s') return 1; // ibus-*
    if (comm[0]=='g' && comm[1]=='m' && comm[2]=='a' && comm[3]=='i' && comm[4]=='n') return 1; // gmain
    if (comm[0]=='g' && comm[1]=='v' && comm[2]=='f' && comm[3]=='s') return 1; // gvfs-*
    if (comm[0]=='K' && comm[1]=='M' && comm[2]=='S') return 1; // KMS thread
    if (comm[0]=='r' && comm[1]=='s' && comm[2]==':') return 1;  // rs:main Q:Reg (rsyslogd worker)
    // Wrappers
    if (comm[0]=='n' && comm[1]=='o' && comm[2]=='h' && comm[3]=='u' && comm[4]=='p') return 1; // nohup
    // Desktop services
    if (comm[0]=='s' && comm[1]=='y' && comm[2]=='s' && comm[3]=='t' && comm[4]=='e' && comm[5]=='m' && comm[6]=='d' && comm[7]=='-') return 1; // systemd-*
    if (comm[0]=='u' && comm[1]=='p' && comm[2]=='o' && comm[3]=='w' && comm[4]=='e') return 1; // upowerd
    return 0;
}

static __always_inline void submit_io(struct pt_regs *ctx, struct file *file,
                                       size_t count, loff_t *pos, u32 opcode) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID || pid < 100) return;
    if (is_blacklisted_comm()) return;

    struct data_t *data = get_data_buf();
    if (!data) return;

    data->d0[0] = 0; data->d1[0] = 0; data->d2[0] = 0; data->d3[0] = 0;
    data->d4[0] = 0; data->d5[0] = 0; data->d6[0] = 0; data->old_d0[0] = 0;

    data->ts = bpf_ktime_get_ns();
    data->pid = pid;
    data->size = count;
    data->opcode = opcode;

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

    if (events.ringbuf_output(data, sizeof(struct data_t), 0) < 0) {
        u32 zero = 0;
        u64 *val = drop_count.lookup(&zero);
        if (val) { *val += 1; }
        u64 initval = 1;
        u64 *pval = drop_by_pid.lookup_or_try_init(&pid, &initval);
        if (pval) { *pval += 1; }
    }
}

int trace_read(struct pt_regs *ctx, struct file *file, char __user *buf,
               size_t count, loff_t *pos) {
    submit_io(ctx, file, count, pos, 2);
    return 0;
}

int trace_write(struct pt_regs *ctx, struct file *file, const char __user *buf,
                size_t count, loff_t *pos) {
    submit_io(ctx, file, count, pos, 1);
    return 0;
}

int trace_rename(struct pt_regs *ctx, struct inode *old_dir, struct dentry *old_dentry,
                 struct inode *new_dir, struct dentry *new_dentry) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID) return 0;
    if (is_blacklisted_comm()) return 0;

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
    if (events.ringbuf_output(data, sizeof(struct data_t), 0) < 0) {
        u32 zero = 0;
        u64 *val = drop_count.lookup(&zero);
        if (val) { *val += 1; }
        u64 initval = 1;
        u64 *pval = drop_by_pid.lookup_or_try_init(&pid, &initval);
        if (pval) { *pval += 1; }
    }
    return 0;
}

// --- Network monitoring: TCP connect + DNS queries ---

struct net_event_t {
    u32 pid;
    u32 opcode;    // 200=TCP_CONNECT, 201=DNS
    u64 ts;
    u32 daddr;     // destination IPv4
    u16 dport;     // destination port
    u16 sport;     // source port
    char comm[16];
};

BPF_RINGBUF_OUTPUT(net_events, 256);

// Store sock pointer on entry, read address on return
BPF_HASH(tcp_connect_sock, u32, struct sock *);

int trace_tcp_connect_entry(struct pt_regs *ctx, struct sock *sk) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID || pid < 100) return 0;
    tcp_connect_sock.update(&pid, &sk);
    return 0;
}

int trace_tcp_connect_return(struct pt_regs *ctx) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    struct sock **skp = tcp_connect_sock.lookup(&pid);
    if (!skp) return 0;

    struct sock *sk = *skp;
    tcp_connect_sock.delete(&pid);

    // Only log if connect succeeded (return value 0 or -EINPROGRESS)
    int ret = PT_REGS_RC(ctx);
    if (ret != 0 && ret != -115) return 0;  // -115 = EINPROGRESS (async connect)

    struct net_event_t evt = {};
    evt.pid = pid;
    evt.opcode = 200;
    evt.ts = bpf_ktime_get_ns();
    bpf_probe_read_kernel(&evt.daddr, sizeof(evt.daddr), &sk->__sk_common.skc_daddr);
    bpf_probe_read_kernel(&evt.dport, sizeof(evt.dport), &sk->__sk_common.skc_dport);
    bpf_get_current_comm(&evt.comm, sizeof(evt.comm));

    net_events.ringbuf_output(&evt, sizeof(evt), 0);
    return 0;
}

// Hook udp_sendmsg to capture DNS queries (port 53)
int trace_udp_send(struct pt_regs *ctx, struct sock *sk) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid == SENSOR_PID || pid < 100) return 0;

    u16 dport;
    bpf_probe_read_kernel(&dport, sizeof(dport), &sk->__sk_common.skc_dport);

    // Only capture DNS (port 53)
    if (dport != __constant_htons(53)) return 0;

    struct net_event_t evt = {};
    evt.pid = pid;
    evt.opcode = 201;
    evt.ts = bpf_ktime_get_ns();
    bpf_probe_read_kernel(&evt.daddr, sizeof(evt.daddr), &sk->__sk_common.skc_daddr);
    evt.dport = dport;
    bpf_get_current_comm(&evt.comm, sizeof(evt.comm));

    net_events.ringbuf_output(&evt, sizeof(evt), 0);
    return 0;
}

// --- Process exit tracepoint: emit sentinel opcode=255 for PID cleanup ---
TRACEPOINT_PROBE(sched, sched_process_exit) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (pid < 100) return 0;

    struct data_t *data = get_data_buf();
    if (!data) return 0;

    __builtin_memset(data, 0, sizeof(struct data_t));
    data->pid = pid;
    data->opcode = 255;
    data->ts = bpf_ktime_get_ns();
    bpf_get_current_comm(&data->comm, sizeof(data->comm));

    if (events.ringbuf_output(data, sizeof(struct data_t), 0) < 0) {
        u32 zero = 0;
        u64 *val = drop_count.lookup(&zero);
        if (val) { *val += 1; }
        u64 initval = 1;
        u64 *pval = drop_by_pid.lookup_or_try_init(&pid, &initval);
        if (pval) { *pval += 1; }
    }
    return 0;
}
"""
