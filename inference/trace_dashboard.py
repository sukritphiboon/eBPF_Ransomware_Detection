#!/usr/bin/env python3
"""
TRACE Dashboard: Web-based real-time ransomware detection.
eBPF sensor + uLSTM inference + Flask dashboard.

Usage:
    sudo python3 inference/trace_dashboard.py --config inference/trace.yaml
"""

import argparse
import logging
import os
import queue
import signal
import sys
import threading
import time

import torch
import yaml

from bpf_program import BPF_SOURCE, OPCODE_EXIT, OPCODE_WRITE, OPCODE_NET_CONNECT, OPCODE_NET_DNS
import socket
import struct
from tokenizer import remap_opcode, tokenize_event
from model_loader import load_model
from pid_state import PIDStateManager
from alert import AlertHandler
from dashboard_state import DashboardState
from web_server import create_app
from heuristics import HeuristicChecker

log = logging.getLogger("trace")

# ── Globals ──────────────────────────────────────────────────────────────────
exiting = False


def load_config(path):
    """Load YAML config with defaults."""
    defaults = {
        "model": {
            "checkpoint": "models/best_clear_ulstm.pth",
            "threshold": 0.85,
            "chunk_size": 100,
            "sustained_chunks": 3,  # require N consecutive high-prob chunks
        },
        "sensor": {
            "disk_prefix": "/media/nattatiya/512GB",
            "stale_timeout": 120,
            "ringbuf_size_mb": 16,
            "blacklist": [
                "gnome-shell", "Xorg", "vboxguest", "VBoxService",
                "VBoxClient", "nohup", "sudo", "sshd", "sftp-server", "systemd",
            ],
        },
        "alert": {
            "action": "log",
            "log_file": "/var/log/trace/alerts.jsonl",
        },
        "web": {
            "host": "0.0.0.0",
            "port": 8842,
            "update_interval": 1.0,
        },
    }
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        # Merge (shallow per section)
        for section in defaults:
            if section in user_cfg:
                defaults[section].update(user_cfg[section])
    return defaults


def parse_args():
    p = argparse.ArgumentParser(description="TRACE Dashboard")
    p.add_argument("--config", default="trace.yaml", help="YAML config file")
    p.add_argument("--model", help="Override model checkpoint path")
    p.add_argument("--threshold", type=float, help="Override threshold")
    p.add_argument("--port", type=int, help="Override web port")
    return p.parse_args()


def main():
    global exiting

    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides
    if args.model:
        cfg["model"]["checkpoint"] = args.model
    if args.threshold:
        cfg["model"]["threshold"] = args.threshold
    if args.port:
        cfg["web"]["port"] = args.port

    # ── Logging ──────────────────────────────────────────────────────────────
    log_dir = os.path.dirname(cfg["alert"]["log_file"])
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                os.path.join(log_dir, "trace.log") if log_dir else "trace.log",
                encoding="utf-8",
            ),
        ],
    )

    # ── Config summary ───────────────────────────────────────────────────────
    threshold = cfg["model"]["threshold"]
    chunk_size = cfg["model"]["chunk_size"]
    sustained_chunks = cfg["model"].get("sustained_chunks", 3)
    chunk_tokens = chunk_size * 2
    disk_prefix = cfg["sensor"]["disk_prefix"]
    monitor_all = disk_prefix.lower() == "all"
    blacklist = [s.encode() for s in cfg["sensor"]["blacklist"]]

    log.info("TRACE Dashboard starting")
    log.info("  Threshold: %.2f, Chunk: %d events", threshold, chunk_size)
    log.info("  Disk: %s, Action: %s", disk_prefix, cfg["alert"]["action"])
    log.info("  Web: %s:%d", cfg["web"]["host"], cfg["web"]["port"])

    # ── 1. Load model ────────────────────────────────────────────────────────
    device = torch.device("cpu")
    model, _ = load_model(cfg["model"]["checkpoint"], device)

    # ── 2. Initialize components ─────────────────────────────────────────────
    ds = DashboardState(
        update_interval=cfg["web"]["update_interval"],
        alert_log_path=cfg["alert"]["log_file"],
    )
    state_mgr = PIDStateManager(stale_timeout=cfg["sensor"]["stale_timeout"])

    alert_handler = AlertHandler(
        action=cfg["alert"]["action"],
        log_path=cfg["alert"]["log_file"],
        on_alert=ds.record_alert,
        snapshot_enabled=cfg["alert"].get("snapshot_enabled", True),
        snapshot_mount=cfg["alert"].get("snapshot_mount", cfg["sensor"]["disk_prefix"]),
    )
    heuristic_checker = HeuristicChecker()

    # Load runtime whitelist from file
    whitelist_file = "/var/log/trace/whitelist.txt"
    if os.path.exists(whitelist_file):
        with open(whitelist_file, "r") as f:
            for line in f:
                name = line.strip()
                if name:
                    ds.runtime_whitelist.add(name.encode())
        if ds.runtime_whitelist:
            log.info("Loaded %d whitelist entries", len(ds.runtime_whitelist))

    # ── 3. Start Flask in daemon thread ──────────────────────────────────────
    app = create_app(ds, alert_handler)
    web_thread = threading.Thread(
        target=lambda: app.run(
            host=cfg["web"]["host"],
            port=cfg["web"]["port"],
            threaded=True,
            use_reloader=False,
        ),
        daemon=True,
        name="flask-web",
    )
    web_thread.start()
    log.info("Web dashboard: http://%s:%d", cfg["web"]["host"], cfg["web"]["port"])

    # ── 4. Compile and attach BPF ────────────────────────────────────────────
    from bcc import BPF

    sensor_pid = os.getpid()
    ringbuf_pages = cfg["sensor"].get("ringbuf_size_mb", 16) * 256  # MB to pages (4096 bytes/page)
    bpf_src = BPF_SOURCE.replace("SENSOR_PID", str(sensor_pid))
    bpf_src = bpf_src.replace("__RINGBUF_SIZE__", str(ringbuf_pages))

    try:
        b = BPF(text=bpf_src)
        b.attach_kprobe(event="vfs_read", fn_name="trace_read")
        b.attach_kprobe(event="vfs_write", fn_name="trace_write")
        b.attach_kprobe(event="vfs_rename", fn_name="trace_rename")
        # Network probes (kprobe entry + kretprobe return for tcp_v4_connect)
        b.attach_kprobe(event="tcp_v4_connect", fn_name="trace_tcp_connect_entry")
        b.attach_kretprobe(event="tcp_v4_connect", fn_name="trace_tcp_connect_return")
        b.attach_kprobe(event="udp_sendmsg", fn_name="trace_udp_send")
        log.info("eBPF probes attached: VFS + Network (sensor PID: %d)", sensor_pid)
    except Exception as e:
        log.error("Failed to attach BPF: %s", e)
        log.error("Make sure you run with sudo and BCC is installed")
        sys.exit(1)

    # ── 5. Network event callback ────────────────────────────────────────────
    def process_net_event(ctx, data, size):
        event = b["net_events"].event(data)
        pid = event.pid
        opcode = event.opcode

        if pid in alerted_pids:
            return

        # Convert IP from int to string
        ip_str = socket.inet_ntoa(struct.pack("I", event.daddr))
        port = socket.ntohs(event.dport)
        comm = event.comm.decode("utf-8", "replace").strip()

        # Skip localhost
        if ip_str.startswith("127.") or ip_str == "0.0.0.0":
            return

        # Get or create PID state for network-only processes too
        ts_sec = event.ts / 1e9
        ps = state_mgr.get_or_create(pid, comm, ts_sec)

        if opcode == OPCODE_NET_CONNECT:
            if len(ps.connections) < 50:
                ps.connections.append({
                    "ip": ip_str, "port": port,
                    "ts": round(ts_sec, 2),
                })
            # Update dashboard with connections
            ds.update_pid(
                pid, comm, ps.prob, ps.event_count, ps.chunk_count,
                ps.write_bytes_total, ps.last_seen - ps.first_seen, ps.alerted,
                ppid=ps.ppid, read_count=ps.read_count,
                write_count=ps.write_count, rename_count=ps.rename_count,
                connections=ps.connections[-10:], dns_queries=ps.dns_queries[-10:],
            )
            log.info("NET PID=%d comm=%s -> %s:%d", pid, comm, ip_str, port)
        elif opcode == OPCODE_NET_DNS:
            if len(ps.dns_queries) < 50:
                ps.dns_queries.append({
                    "ip": ip_str,
                    "ts": round(ts_sec, 2),
                })
            ds.update_pid(
                pid, comm, ps.prob, ps.event_count, ps.chunk_count,
                ps.write_bytes_total, ps.last_seen - ps.first_seen, ps.alerted,
                ppid=ps.ppid, read_count=ps.read_count,
                write_count=ps.write_count, rename_count=ps.rename_count,
                connections=ps.connections[-10:], dns_queries=ps.dns_queries[-10:],
            )

    # ── 6. I/O Event: fast consumer + inference worker ──────────────────────
    alerted_pids = set()
    event_queue = queue.Queue(maxsize=500_000)

    def process_event(ctx, data, size):
        """Fast callback — copy event fields and enqueue. No inference here."""
        event = b["events"].event(data)
        pid = event.pid
        opcode = event.opcode

        # Process exit -> cleanup (fast, keep in callback)
        if opcode == OPCODE_EXIT:
            state_mgr.remove(pid)
            ds.remove_pid(pid)
            return

        # Count ALL hooked events (before any filter)
        ds.record_hooked(pid)

        # Already alerted — skip
        if pid in alerted_pids:
            return

        # Blacklist + runtime whitelist
        pname = event.comm
        if any(p in pname for p in blacklist):
            ds.record_filtered(pname.decode("utf-8", "replace").strip())
            return
        if pname in ds.runtime_whitelist:
            ds.record_filtered(pname.decode("utf-8", "replace").strip())
            return

        # Copy fields (ctypes objects are tied to ring buffer memory)
        try:
            event_queue.put_nowait((
                pid, event.ppid, opcode, event.ts, event.size, event.offset,
                bytes(pname),
                bytes(event.disk_name),
                bytes(event.d0), bytes(event.d1), bytes(event.d2),
                bytes(event.d3), bytes(event.d4), bytes(event.d5),
                bytes(event.d6),
            ))
        except queue.Full:
            ds.lost_events += 1  # count Python queue drops alongside BPF drops

    def inference_worker():
        """Worker thread — tokenize + inference from queue."""
        nonlocal state_mgr, alert_handler, model, device, alerted_pids

        while not exiting:
            try:
                item = event_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            (pid, ppid, opcode, ts, size, offset,
             pname, disk_name,
             d0, d1, d2, d3, d4, d5, d6) = item

            # Path reconstruction
            parts = []
            for val_bytes in [d6, d5, d4, d3, d2, d1, d0]:
                val = val_bytes.decode("utf-8", "replace").strip('\x00').strip()
                if val and val != "/":
                    parts.append(val)
            rel_path = "/".join(parts)
            if not rel_path:
                continue

            # Disk filter
            dn = disk_name.decode("utf-8", "replace").strip('\x00').strip()
            if "nvme" in dn:
                full_path = f"/media/nattatiya/512GB/{rel_path}"
            else:
                full_path = f"/{rel_path}"

            if not monitor_all:
                if not full_path.startswith(disk_prefix):
                    continue

            ds.record_event()
            ts_sec = ts / 1e9
            model_opcode = remap_opcode(opcode)
            pname_str = pname.decode("utf-8", "replace").strip('\x00').strip()
            ps = state_mgr.get_or_create(pid, pname_str, ts_sec)

            if ps.alerted:
                continue

            # Track I/O counters + PPID
            ps.ppid = ppid
            if opcode == OPCODE_WRITE:
                ps.write_bytes_total += size
                ps.write_count += 1
                ds.record_write_bytes(size)
                if len(ps.paths_written) < 1000:
                    ps.paths_written.add(full_path)
            elif opcode == 2:  # READ (sensor opcode)
                ps.read_count += 1
                ds.record_read_bytes(size)
                if len(ps.paths_read) < 1000:
                    ps.paths_read.add(full_path)
            elif opcode == 5:  # RENAME
                ps.rename_count += 1

            # Tokenize
            t1, t2 = tokenize_event(
                ts_sec=ts_sec,
                model_opcode=model_opcode,
                size=size,
                offset=offset,
                prev_ts_sec=ps.prev_ts,
                path=full_path,
                last_read_map=ps.last_read_map,
            )
            ps.token_buffer.append(t1)
            ps.token_buffer.append(t2)
            ps.prev_ts = ts_sec
            ps.event_count += 1
            ps.last_seen = ts_sec

            # Inference when chunk ready
            if len(ps.token_buffer) >= chunk_tokens:
                chunk = ps.token_buffer[:chunk_tokens]
                ps.token_buffer = ps.token_buffer[chunk_tokens:]

                tensor = torch.tensor([chunk], dtype=torch.long, device=device)
                with torch.no_grad():
                    logits, ps.hidden = model(tensor, ps.hidden)
                    ps.hidden = (ps.hidden[0].detach(), ps.hidden[1].detach())

                ps.prob = torch.sigmoid(logits).item()
                ps.chunk_count += 1

                # Update dashboard
                pid_kwargs = dict(
                    ppid=ps.ppid, read_count=ps.read_count,
                    write_count=ps.write_count, rename_count=ps.rename_count,
                    connections=ps.connections[-10:], dns_queries=ps.dns_queries[-10:],
                )
                ds.update_pid(
                    pid, pname_str, ps.prob, ps.event_count, ps.chunk_count,
                    ps.write_bytes_total, ps.last_seen - ps.first_seen, ps.alerted,
                    consecutive_high=ps.consecutive_high, suppressed=ps.suppressed,
                    **pid_kwargs,
                )

                # Sustained probability check
                if ps.prob >= threshold:
                    ps.consecutive_high += 1
                else:
                    ps.consecutive_high = 0

                if ps.consecutive_high >= sustained_chunks:
                    should_alert, reasons = heuristic_checker.check(
                        pid, pname_str, ps.prob, ps.paths_written, ps.write_bytes_total,
                        ps.rename_count,  # R2.2 fix (2026-10-27): was tracked but unused
                    )
                    if should_alert:
                        ps.alert_bytes = ps.write_bytes_total
                        ps.alerted = True
                        alerted_pids.add(pid)
                        ds.update_pid(
                            pid, pname_str, ps.prob, ps.event_count, ps.chunk_count,
                            ps.write_bytes_total, ps.last_seen - ps.first_seen, True,
                            consecutive_high=ps.consecutive_high,
                            **pid_kwargs,
                        )
                        log.warning("ALERT PID=%d comm=%s prob=%.3f reasons=%s",
                                    pid, pname_str, ps.prob, reasons)
                        alert_handler.alert(ps)
                    else:
                        log.info("SUPPRESSED PID=%d comm=%s prob=%.3f reasons=%s",
                                 pid, pname_str, ps.prob, reasons)
                        ps.suppressed = True
                        ps.alerted = True
                        alerted_pids.add(pid)
                        ds.update_pid(
                            pid, pname_str, ps.prob, ps.event_count, ps.chunk_count,
                            ps.write_bytes_total, ps.last_seen - ps.first_seen, False,
                            consecutive_high=ps.consecutive_high, suppressed=True,
                            **pid_kwargs,
                        )

    # Start inference worker thread
    worker = threading.Thread(target=inference_worker, daemon=True, name="inference-worker")
    worker.start()
    log.info("Inference worker thread started")

    # ── 7. Ring buffer + signal handlers ────────────────────────────────────
    b["events"].open_ring_buffer(process_event)
    b["net_events"].open_ring_buffer(process_net_event)

    # ── Signal handlers ────────────────────────────────────────────────────
    def sig_handler(signum, frame):
        global exiting
        exiting = True
        log.info("Shutting down...")

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # ── 8. Main loop ─────────────────────────────────────────────────────────
    log.info("TRACE monitoring active")
    last_status = time.monotonic()

    try:
        while not exiting:
            b.ring_buffer_poll(timeout=100)

            now = time.monotonic()
            if now - last_status >= 30.0:
                cleaned = state_mgr.cleanup_stale(now)
                stats = state_mgr.get_stats()
                # Read BPF-side drop counter (ringbuf overflow)
                drop_total = sum(sum(v) for v in b["drop_count"].values())
                ds.lost_events = drop_total
                # Read per-PID drop counts
                drop_pids = {}
                for k, v in b["drop_by_pid"].items():
                    pid_key = k.value
                    total = sum(v)
                    if total > 0:
                        drop_pids[pid_key] = total
                ds.drop_by_pid = drop_pids
                ds.snapshot_enabled = alert_handler._snapshot_enabled
                log.info("events=%s dropped=%d pids=%d alerts=%d cleaned=%d",
                         f"{ds.total_events:,}", ds.lost_events,
                         stats["active_pids"], alert_handler.alert_count, cleaned)
                last_status = now
    except KeyboardInterrupt:
        pass
    finally:
        alert_handler.close()
        log.info("Final: events=%s alerts=%d", f"{ds.total_events:,}",
                 alert_handler.alert_count)


if __name__ == "__main__":
    main()
