#!/usr/bin/env python3
"""Bare micro-LSTM bench detector — the STRUCTURAL TWIN of trace_realtime_rf.py.

Purpose: a fair, apples-to-apples bare-vs-bare head-to-head with the RF on the
SAME live eBPF sensor under load. This is Stage-1 ONLY (no heuristics, no alert
file, no dashboard, no stale-cleanup) so the ONLY difference from
trace_realtime_rf.py is the per-event model work:
    uLSTM : tokenize_event() x2 tokens  ->  LSTM forward every chunk
    RF    : cumulative feature update   ->  rf.predict_proba every chunk
Everything else (eBPF sensor, ring-buffer poll loop, blacklist, path filter,
counters, --bench-mode, --duration, the [RESULT] line, the per-PID state_bytes
accounting) is identical so the comparison is clean.

Per-PID state (the honest bare-deployment cost):
    - hidden (h,c): 2 x [1,1,HIDDEN] float32  -> CONSTANT 512 B (HIDDEN=64)
    - token_buffer: <= chunk_size*2 ints       -> bounded
    - last_read_map: path -> (offset,end)       -> GROWS with distinct READ paths
                                                   (needed for the WaR/RaR aux bit)
state_bytes() counts the last_read_map the SAME way trace_realtime_rf.py counts
its last_read map, so the delta vs RF is exactly RF's extra distinct-PATH set
(the n_unique_paths feature) — which the uLSTM does not keep because the hidden
state compresses path history. That delta is the measured memory advantage.

Usage:  sudo <venv>/bin/python3 trace_realtime_ulstm_bench.py \
            --model clear_ulstm_merged_final.pth --disk-prefix all --duration 90 --bench-mode
"""
import argparse, os, signal, time
import torch

from bpf_program import BPF_SOURCE, OPCODE_EXIT, OPCODE_WRITE, OPCODE_READ, OPCODE_RENAME
from tokenizer import remap_opcode, tokenize_event
from model_loader import load_model

try:
    import psutil
    _PROC = psutil.Process()
except Exception:
    _PROC = None

BLACKLIST = [b"gnome-shell", b"Xorg", b"vboxguest", b"VBoxService", b"VBoxClient",
             b"KMS thread", b"nohup", b"sudo", b"sshd", b"sftp-server", b"systemd"]

exiting = False
total_events = 0
lost_events = 0


class LiveULSTM:
    """Per-PID streaming state — bare Stage-1 uLSTM (matches pid_state minus heuristics)."""
    __slots__ = ("token_buffer", "hidden", "last_read_map", "prev_ts",
                 "n", "wb", "since", "alerted", "hi", "hidden_dim")

    def __init__(self):
        self.token_buffer = []
        self.hidden = None
        self.last_read_map = {}
        self.prev_ts = None
        self.n = 0
        self.wb = 0
        self.since = 0
        self.alerted = False
        self.hi = 0
        self.hidden_dim = 64

    def state_bytes(self):
        hidden_b = 2 * self.hidden_dim * 4 if self.hidden is not None else 0   # h,c float32 -> 512 B const
        tb = 8 * len(self.token_buffer)                                        # bounded <= chunk*2 ints
        lr = sum(len(p) for p in self.last_read_map) + 64 * len(self.last_read_map)  # same as RF last_read
        return 5 * 8 + hidden_b + tb + lr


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
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--bench-mode", action="store_true",
                    help="keep processing after alert (measure sustained throughput/memory)")
    args = ap.parse_args()
    monitor_all = args.disk_prefix.lower() == "all"
    chunk_tokens = args.chunk_size * 2

    device = torch.device("cpu")
    model, _ = load_model(args.model, device)
    hidden_dim = getattr(getattr(model, "lstm", None), "hidden_size", 64)
    print(f"[SYS] uLSTM live bench | model={os.path.basename(args.model)} "
          f"hidden={hidden_dim} chunk={args.chunk_size} dur={args.duration}s bench={args.bench_mode}")

    states = {}; alerts = [0]; predicts = [0]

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
            st = states[pid] = LiveULSTM(); st.hidden_dim = hidden_dim
        if st.alerted and not args.bench_mode:
            return
        ts = ev.ts / 1e9
        if st.prev_ts is None:
            st.prev_ts = ts
        mop = remap_opcode(op)
        t1, t2 = tokenize_event(ts, mop, ev.size, ev.offset, st.prev_ts, full, st.last_read_map)
        st.token_buffer.append(t1); st.token_buffer.append(t2)
        st.prev_ts = ts; st.n += 1
        if op == OPCODE_WRITE:
            st.wb += ev.size
        st.since += 1
        if len(st.token_buffer) >= chunk_tokens:
            chunk = st.token_buffer[:chunk_tokens]
            st.token_buffer = st.token_buffer[chunk_tokens:]
            st.since = 0
            tensor = torch.tensor([chunk], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, st.hidden = model(tensor, st.hidden)
                st.hidden = (st.hidden[0].detach(), st.hidden[1].detach())
            prob = torch.sigmoid(logits).item()
            predicts[0] += 1
            st.hi = st.hi + 1 if prob >= args.threshold else 0
            if st.hi >= args.sustained and not st.alerted:
                st.alerted = True; alerts[0] += 1

    b["events"].open_ring_buffer(on_event)

    def stop(*_):
        global exiting; exiting = True
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)

    t_start = time.monotonic(); last = t_start; peak_rss = 0.0
    print("[SYS] monitoring... (Ctrl+C or auto-stop)")
    while not exiting:
        b.ring_buffer_poll(timeout=100)
        now = time.monotonic()
        if now - last >= 10.0:
            lost_events = sum(sum(v) for v in b["drop_count"].values())
            rss = _PROC.memory_info().rss / 1e6 if _PROC else 0.0
            peak_rss = max(peak_rss, rss)
            agg_state = sum(s.state_bytes() for s in states.values())
            print(f"[SYS] t={now-t_start:4.0f}s events={total_events:,} dropped={lost_events:,} "
                  f"pids={len(states)} predicts={predicts[0]:,} alerts={alerts[0]} "
                  f"rss={rss:.0f}MB agg_pid_state={agg_state/1e6:.2f}MB")
            last = now
        if now - t_start >= args.duration:
            break

    lost_events = sum(sum(v) for v in b["drop_count"].values())
    rss = _PROC.memory_info().rss / 1e6 if _PROC else 0.0
    peak_rss = max(peak_rss, rss)
    agg_state = sum(s.state_bytes() for s in states.values())
    print(f"\n[RESULT] model=uLSTM events={total_events:,} dropped={lost_events:,} "
          f"drop_rate={100*lost_events/max(total_events+lost_events,1):.3f}% "
          f"pids={len(states)} predicts={predicts[0]:,} alerts={alerts[0]} "
          f"peak_rss={peak_rss:.0f}MB agg_pid_state={agg_state/1e6:.2f}MB")


if __name__ == "__main__":
    main()
