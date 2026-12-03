#!/usr/bin/env python3
"""Live RF detector — streaming Random-Forest analog of trace_realtime.py.

Reuses the SAME eBPF sensor (bpf_program.py) and main loop, but replaces the
micro-LSTM with the trained streaming RF (rf_stream_final_all_families.joblib).
Per PID it maintains cumulative aggregate features (matching baseline_streaming /
baseline_rf_inference) and a GROWING unique-path set, computes WaR/RaR live
(compute_war_rar_event inlined), and predicts every chunk_size events.

Purpose: measure real-time deployability head-to-head with the prototype on the
live sensor under load — ring-buffer drops (b["drop_count"]), process RSS, and the
aggregate per-PID path-set memory (the unbounded-state cost). Detection is
secondary here (benign-I/O stress test); alerts are counted but not actioned.

Usage:  sudo <venv>/bin/python3 trace_realtime_rf.py --model rf_stream_final_all_families.joblib \
            --disk-prefix /media/nattatiya/512GB --duration 90
"""
import argparse, math, os, signal, sys, time
import numpy as np
import joblib
import psutil

from bpf_program import BPF_SOURCE, OPCODE_EXIT, OPCODE_WRITE, OPCODE_READ, OPCODE_RENAME

FEATURES = ["write_ratio", "read_ratio", "rename_ratio", "log_total_events",
            "log_total_write_bytes", "war_rate", "rar_rate", "mean_write_size",
            "duration_s", "events_per_s", "n_unique_paths", "mean_path_depth",
            "frac_writes_user_data", "frac_writes_system", "frac_inplace_writes"]
SYSTEM_PATHS = ("/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/", "/snap/",
                "/proc/", "/sys/", "/run/", "/tmp/", "/dev/")
USER_DATA_PATHS = ("/home/", "/media/", "/mnt/", "/opt/", "/srv/", "/root/")
BLACKLIST = [b"gnome-shell", b"Xorg", b"vboxguest", b"VBoxService", b"VBoxClient",
             b"KMS thread", b"nohup", b"sudo", b"sshd", b"sftp-server", b"systemd"]

exiting = False
total_events = 0
lost_events = 0


def remap_opcode(op):           # sensor READ=2 -> model READ=0 (for WaR/RaR)
    return 0 if op == OPCODE_READ else op


class LiveRF:
    """Per-PID cumulative streaming state (matches baseline_streaming features)."""
    __slots__ = ("n", "nw", "nr", "nrn", "cwb", "cwar", "crar", "cdepth", "cinp",
                 "cusr", "csys", "t0", "t1", "paths", "last_read", "since", "alerted", "hi")

    def __init__(self):
        self.n = self.nw = self.nr = self.nrn = 0
        self.cwb = self.cwar = self.crar = self.cdepth = self.cinp = self.cusr = self.csys = 0.0
        self.t0 = None; self.t1 = 0.0
        self.paths = set(); self.last_read = {}
        self.since = 0; self.alerted = False; self.hi = 0

    def update(self, op, size, offset, path, ts):
        end = offset + size
        mop = remap_opcode(op)                         # WaR/RaR (latest-read-per-path)
        war = rar = 0
        if mop == OPCODE_WRITE:
            r = self.last_read.get(path)
            if r and min(end, r[1]) > max(offset, r[0]):
                war = 1
        elif mop == 0:
            r = self.last_read.get(path)
            if r and min(end, r[1]) > max(offset, r[0]):
                rar = 1
            self.last_read[path] = (offset, end)
        self.n += 1
        if op == OPCODE_WRITE:
            self.nw += 1; self.cwb += size
            if offset == 0: self.cinp += 1
            if path.startswith(USER_DATA_PATHS): self.cusr += 1
            if path.startswith(SYSTEM_PATHS): self.csys += 1
        elif op == OPCODE_READ:
            self.nr += 1
        elif op == OPCODE_RENAME:
            self.nrn += 1
        self.cwar += war; self.crar += rar
        self.cdepth += path.count("/")
        self.paths.add(path)
        if self.t0 is None: self.t0 = ts
        self.t1 = ts
        self.since += 1

    def features(self):
        n = self.n; cw = max(self.nw, 1); dur = self.t1 - self.t0
        return np.array([[self.nw / n, self.nr / n, self.nrn / n, math.log1p(n),
                          math.log1p(self.cwb), self.cwar / n, self.crar / n, self.cwb / cw,
                          dur, n / max(dur, 1e-6), float(len(self.paths)), self.cdepth / n,
                          self.cusr / cw, self.csys / cw, self.cinp / cw]], dtype=np.float64)

    def state_bytes(self):
        return 13 * 8 + sum(len(p) for p in self.paths) + 56 * len(self.paths) + 64 * len(self.last_read)


def build_path(event):
    parts = []
    for attr in ["d6", "d5", "d4", "d3", "d2", "d1", "d0"]:
        v = getattr(event, attr).decode("utf-8", "replace").strip()
        if v and v != "/":
            parts.append(v)
    return "/".join(parts)


def main():
    global exiting, total_events, lost_events
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--chunk-size", type=int, default=100)
    ap.add_argument("--sustained", type=int, default=3)
    ap.add_argument("--disk-prefix", default="/media/nattatiya/512GB")
    ap.add_argument("--duration", type=float, default=90.0, help="auto-stop after N seconds")
    ap.add_argument("--bench-mode", action="store_true",
                    help="keep processing after alert (measure sustained throughput/memory)")
    args = ap.parse_args()
    monitor_all = args.disk_prefix.lower() == "all"

    rf = joblib.load(args.model)
    try: rf.n_jobs = 1
    except Exception: pass
    ip = list(rf.classes_).index(1)
    print(f"[SYS] RF live detector | model={os.path.basename(args.model)} "
          f"feats={rf.n_features_in_} chunk={args.chunk_size} dur={args.duration}s")

    states = {}; alerts = [0]; predicts = [0]
    proc = psutil.Process()

    from bcc import BPF
    sensor_pid = os.getpid()
    src = BPF_SOURCE.replace("SENSOR_PID", str(sensor_pid)).replace("__RINGBUF_SIZE__", str(16 * 256))
    b = BPF(text=src)
    b.attach_kprobe(event="vfs_read", fn_name="trace_read")
    b.attach_kprobe(event="vfs_write", fn_name="trace_write")
    b.attach_kprobe(event="vfs_rename", fn_name="trace_rename")
    print(f"[SYS] eBPF attached (sensor pid {sensor_pid})")

    def on_event(ctx, data, size):
        global total_events
        ev = b["events"].event(data)
        op = ev.opcode; pid = ev.pid
        if op == OPCODE_EXIT:
            states.pop(pid, None); return
        if any(p in ev.comm for p in BLACKLIST):
            return
        rel = build_path(ev)
        if not rel:
            return
        disk = ev.disk_name.decode("utf-8", "replace").strip()
        full = f"/media/nattatiya/512GB/{rel}" if "nvme" in disk else f"/{rel}"
        if not monitor_all and not full.startswith(args.disk_prefix):
            return
        total_events += 1
        st = states.get(pid)
        if st is None:
            st = states[pid] = LiveRF()
        if st.alerted and not args.bench_mode:
            return                                  # normal: stop after alert; bench: keep measuring
        st.update(op, ev.size, ev.offset, full, ev.ts / 1e9)
        if st.since >= args.chunk_size:
            st.since = 0
            prob = float(rf.predict_proba(st.features())[0, ip])
            predicts[0] += 1
            st.hi = st.hi + 1 if prob >= args.threshold else 0
            if st.hi >= args.sustained and not st.alerted:
                st.alerted = True; alerts[0] += 1

    b["events"].open_ring_buffer(on_event)

    def stop(*_):
        global exiting; exiting = True
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)

    t_start = time.monotonic(); last = t_start
    peak_rss = 0.0
    print("[SYS] monitoring... (Ctrl+C or auto-stop)")
    while not exiting:
        b.ring_buffer_poll(timeout=100)
        now = time.monotonic()
        if now - last >= 10.0:
            lost_events = sum(sum(v) for v in b["drop_count"].values())
            rss = proc.memory_info().rss / 1e6
            peak_rss = max(peak_rss, rss)
            agg_state = sum(s.state_bytes() for s in states.values())
            print(f"[SYS] t={now-t_start:4.0f}s events={total_events:,} dropped={lost_events:,} "
                  f"pids={len(states)} predicts={predicts[0]:,} alerts={alerts[0]} "
                  f"rss={rss:.0f}MB agg_pid_state={agg_state/1e6:.2f}MB")
            last = now
        if now - t_start >= args.duration:
            break

    lost_events = sum(sum(v) for v in b["drop_count"].values())
    rss = proc.memory_info().rss / 1e6; peak_rss = max(peak_rss, rss)
    agg_state = sum(s.state_bytes() for s in states.values())
    print(f"\n[RESULT] model=RF events={total_events:,} dropped={lost_events:,} "
          f"drop_rate={100*lost_events/max(total_events+lost_events,1):.3f}% "
          f"pids={len(states)} predicts={predicts[0]:,} alerts={alerts[0]} "
          f"peak_rss={peak_rss:.0f}MB agg_pid_state={agg_state/1e6:.2f}MB")


if __name__ == "__main__":
    main()
