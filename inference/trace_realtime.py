#!/usr/bin/env python3
"""
TRACE: Token-based Ransomware Analysis via Continuous eBPF
Real-time ransomware detection using eBPF + stateful micro-LSTM.

Usage:
    sudo python3 inference/trace_realtime.py \\
        --model models/best_clear_ulstm.pth \\
        --threshold 0.30 \\
        --chunk-size 100 \\
        --action log \\
        --disk-prefix /media/nattatiya/512GB
"""

import argparse
import os
import signal
import sys
import time

import torch

from bpf_program import BPF_SOURCE, OPCODE_EXIT, OPCODE_WRITE
from tokenizer import remap_opcode, tokenize_event
from model_loader import load_model
from pid_state import PIDStateManager
from alert import AlertHandler


# ── Blacklisted process names (system noise) ─────────────────────────────────
BLACKLIST = [b"gnome-shell", b"Xorg", b"vboxguest", b"VBoxService",
             b"VBoxClient", b"KMS thread", b"nohup", b"sudo", b"sshd",
             b"sftp-server", b"systemd"]


# ── Globals ──────────────────────────────────────────────────────────────────
exiting = False
total_events = 0
lost_events = 0


def parse_args():
    p = argparse.ArgumentParser(description="TRACE real-time ransomware detection")
    p.add_argument("--model", default="models/best_clear_ulstm.pth",
                   help="Path to Stage 1 uLSTM checkpoint")
    p.add_argument("--threshold", type=float, default=0.30,
                   help="Detection threshold (default: 0.30)")
    p.add_argument("--chunk-size", type=int, default=100,
                   help="Events per LSTM chunk (default: 100)")
    p.add_argument("--sustained", type=int, default=3,
                   help="Consecutive high-prob chunks before alert (default: 3)")
    p.add_argument("--action", choices=["log", "kill", "quarantine"], default="log",
                   help="Alert action (default: log)")
    p.add_argument("--log-file", default="/var/log/trace/alerts.jsonl",
                   help="Alert log file path")
    p.add_argument("--disk-prefix", default="/media/nattatiya/512GB",
                   help="Disk path prefix to monitor (use 'all' for everything)")
    p.add_argument("--stale-timeout", type=float, default=120.0,
                   help="Seconds before stale PID cleanup (default: 120)")
    p.add_argument("--verbose", action="store_true",
                   help="Print per-chunk inference results")
    return p.parse_args()


def build_path(event):
    """Reconstruct file path from 7-level dentry walk (same as sensor_full.py)."""
    parts = []
    for attr in ["d6", "d5", "d4", "d3", "d2", "d1", "d0"]:
        val = getattr(event, attr).decode("utf-8", "replace").strip()
        if val and val != "/":
            parts.append(val)
    return "/".join(parts)


def main():
    global exiting, total_events, lost_events

    args = parse_args()
    monitor_all = (args.disk_prefix.lower() == "all")
    chunk_tokens = args.chunk_size * 2  # 2 tokens per event

    # ── 1. Load model ────────────────────────────────────────────────────────
    device = torch.device("cpu")
    model, _ = load_model(args.model, device)
    print(f"[SYS] Threshold: {args.threshold}, Chunk: {args.chunk_size} events, "
          f"Action: {args.action}")

    # ── 2. Initialize components ─────────────────────────────────────────────
    state_mgr = PIDStateManager(stale_timeout=args.stale_timeout)
    alert_handler = AlertHandler(action=args.action, log_path=args.log_file)

    # ── 3. Compile and attach BPF ────────────────────────────────────────────
    from bcc import BPF

    sensor_pid = os.getpid()
    ringbuf_pages = 16 * 256  # 16 MB = 4096 pages (4096 bytes/page)
    bpf_src = BPF_SOURCE.replace("SENSOR_PID", str(sensor_pid))
    bpf_src = bpf_src.replace("__RINGBUF_SIZE__", str(ringbuf_pages))

    try:
        b = BPF(text=bpf_src)
        b.attach_kprobe(event="vfs_read", fn_name="trace_read")
        b.attach_kprobe(event="vfs_write", fn_name="trace_write")
        b.attach_kprobe(event="vfs_rename", fn_name="trace_rename")
        print(f"[SYS] eBPF probes attached (sensor PID: {sensor_pid})")
    except Exception as e:
        print(f"[ERR] Failed to attach BPF: {e}")
        print("[ERR] Make sure you run with sudo and BCC is installed")
        sys.exit(1)

    # ── 4. Define event callback ─────────────────────────────────────────────
    alerted_pids = set()  # persistent across PID state resets (thread exits)

    def process_event(ctx, data, size):
        global total_events
        nonlocal state_mgr, alert_handler, model, device, alerted_pids

        event = b["events"].event(data)
        pid = event.pid
        opcode = event.opcode

        # Process exit sentinel -> cleanup PID state (but keep alerted_pids)
        if opcode == OPCODE_EXIT:
            state_mgr.remove(pid)
            return

        # Skip PIDs that already triggered alert (survives state reset)
        if pid in alerted_pids:
            return

        # Blacklist filter
        pname = event.comm
        if any(p in pname for p in BLACKLIST):
            return

        # Path reconstruction
        rel_path = build_path(event)
        if not rel_path:
            return

        # Disk filter
        disk_name = event.disk_name.decode("utf-8", "replace").strip()
        if "nvme" in disk_name:
            full_path = f"/media/nattatiya/512GB/{rel_path}"
        else:
            full_path = f"/{rel_path}"

        if not monitor_all:
            if not full_path.startswith(args.disk_prefix):
                return  # only monitor target disk

        total_events += 1

        # Timestamp: convert kernel ns to seconds
        ts_sec = event.ts / 1e9

        # Opcode remap for model: sensor READ=2 -> model READ=0
        model_opcode = remap_opcode(opcode)

        # Get or create PID state
        pname_str = pname.decode("utf-8", "replace").strip()
        ps = state_mgr.get_or_create(pid, pname_str, ts_sec)

        if ps.alerted:
            return

        # Track write bytes
        if opcode == OPCODE_WRITE:
            ps.write_bytes_total += event.size

        # Incremental tokenization
        t1, t2 = tokenize_event(
            ts_sec=ts_sec,
            model_opcode=model_opcode,
            size=event.size,
            offset=event.offset,
            prev_ts_sec=ps.prev_ts,
            path=full_path,
            last_read_map=ps.last_read_map,
        )
        ps.token_buffer.append(t1)
        ps.token_buffer.append(t2)
        ps.prev_ts = ts_sec
        ps.event_count += 1
        ps.last_seen = ts_sec

        # Check if chunk is ready
        if len(ps.token_buffer) >= chunk_tokens:
            chunk = ps.token_buffer[:chunk_tokens]
            ps.token_buffer = ps.token_buffer[chunk_tokens:]

            tensor = torch.tensor([chunk], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, ps.hidden = model(tensor, ps.hidden)
                ps.hidden = (ps.hidden[0].detach(), ps.hidden[1].detach())

            ps.prob = torch.sigmoid(logits).item()
            ps.chunk_count += 1

            if args.verbose:
                print(f"  [INF] PID={pid} comm={pname_str} "
                      f"chunk={ps.chunk_count} prob={ps.prob:.4f}")

            # Sustained probability check
            if ps.prob >= args.threshold:
                ps.consecutive_high += 1
            else:
                ps.consecutive_high = 0

            if ps.consecutive_high >= args.sustained:
                ps.alert_bytes = ps.write_bytes_total
                alert_handler.alert(ps)
                ps.alerted = True
                alerted_pids.add(pid)

    # ── 5. Open ring buffer ─────────────────────────────────────────────────
    b["events"].open_ring_buffer(process_event)

    # ── 6. Signal handlers ───────────────────────────────────────────────────
    def sig_handler(signum, frame):
        global exiting
        exiting = True
        print("\n[SYS] Shutting down gracefully...")

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # ── 7. Main loop ─────────────────────────────────────────────────────────
    print(f"[SYS] TRACE monitoring active. Disk: {args.disk_prefix}")
    print(f"[SYS] Press Ctrl+C to stop.\n")

    last_status = time.monotonic()
    STATUS_INTERVAL = 30.0

    try:
        while not exiting:
            b.ring_buffer_poll(timeout=100)

            now = time.monotonic()
            if now - last_status >= STATUS_INTERVAL:
                cleaned = state_mgr.cleanup_stale(now)
                stats = state_mgr.get_stats()
                # Read BPF-side drop counter (ringbuf overflow)
                lost_events = sum(sum(v) for v in b["drop_count"].values())
                print(f"[SYS] events={total_events:,} dropped={lost_events} "
                      f"pids={stats['active_pids']} "
                      f"alerts={alert_handler.alert_count} "
                      f"cleaned={cleaned}")
                last_status = now
    except KeyboardInterrupt:
        pass
    finally:
        alert_handler.close()
        stats = state_mgr.get_stats()
        print(f"\n[SYS] Final: events={total_events:,} lost={lost_events} "
              f"alerts={alert_handler.alert_count}")
        print(f"[SYS] PIDs: created={stats['total_created']} "
              f"removed={stats['total_removed']} "
              f"active={stats['active_pids']}")
        if lost_events > 0:
            print(f"[WARN] Lost {lost_events} events due to high I/O load")


if __name__ == "__main__":
    main()
