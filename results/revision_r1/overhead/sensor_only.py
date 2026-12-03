#!/usr/bin/env python3
"""
sensor_only.py - overhead measurement helper (Task C, revision R1).

Loads the SAME BPF program as the deployed service (inference/bpf_program.py,
BPF_SOURCE), attaches the SAME probes as inference/trace_dashboard.py, and drains
the ring buffers with an almost empty callback (one integer increment per event).
There is NO tokenizer, NO model, NO heuristics and NO web server here.

Purpose: separate the cost of the eBPF sensor (kernel probes + ring buffer +
minimal user-space drain) from the cost of the full pipeline.

This file does not modify any existing project file. It must run as root, with the
python interpreter that has BCC installed (the service uses /opt/trace/venv).

Usage (normally started by run_overhead.py):
    sudo /opt/trace/venv/bin/python3 sensor_only.py --stats-file /tmp/so_stats.json
Stop with SIGTERM or SIGINT; a final stats file with "final": true is written.
SIGUSR1 makes the process rewrite the stats file immediately (the runner uses this so the
counters it reads are never up to one interval old).
"""

import argparse
import json
import os
import signal
import sys
import time

_exiting = False
_dump_now = False
_seq = 0


def _proc_status_kb(pid, key):
    try:
        with open("/proc/%d/status" % pid, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except Exception:
        pass
    return -1


def _proc_cpu_seconds(pid):
    try:
        with open("/proc/%d/stat" % pid, "r", encoding="utf-8") as f:
            fields = f.read().rsplit(")", 1)[-1].split()
        tck = os.sysconf("SC_CLK_TCK")
        return int(fields[11]) / tck, int(fields[12]) / tck
    except Exception:
        return -1.0, -1.0


def write_stats(path, payload):
    """Atomic write so the runner never reads a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def build_payload(pid, counters, drops, ready, final, t0):
    global _seq
    _seq += 1
    ut, st = _proc_cpu_seconds(pid)
    return {
        "seq": _seq,
        "pid": pid,
        "ready": ready,
        "final": final,
        "uptime_s": round(time.monotonic() - t0, 3),
        "io_events": counters["io"],
        "net_events": counters["net"],
        "bpf_drops": drops,
        "rss_kb": _proc_status_kb(pid, "VmRSS"),
        "hwm_kb": _proc_status_kb(pid, "VmHWM"),
        "cpu_user_s": ut,
        "cpu_sys_s": st,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="eBPF sensor-only consumer (no model)")
    ap.add_argument("--trace-dir", default="/opt/trace",
                    help="directory that contains bpf_program.py (deployed copy)")
    ap.add_argument("--ringbuf-mb", type=int, default=16,
                    help="ring buffer size in MB (service default is 16; the runner passes the "
                         "value read from the deployed yaml)")
    ap.add_argument("--stats-file", required=True,
                    help="JSON file rewritten about once per second")
    ap.add_argument("--no-net", action="store_true",
                    help="do not attach the tcp/udp probes (VFS probes only)")
    ap.add_argument("--interval", type=float, default=1.0)
    return ap.parse_args(argv)


def main(argv=None):
    global _exiting, _dump_now
    args = parse_args(argv)

    sys.path.insert(0, args.trace_dir)
    from bpf_program import BPF_SOURCE   # deployed BPF C source, unchanged
    from bcc import BPF

    pid = os.getpid()
    pages = args.ringbuf_mb * 256        # 4096-byte pages, same formula as the service
    src = BPF_SOURCE.replace("SENSOR_PID", str(pid))
    src = src.replace("__RINGBUF_SIZE__", str(pages))
    no_submit = os.environ.get("OVH_NO_SUBMIT") == "1"
    if no_submit:
        # "kernel-only" condition for the overhead campaign v2: the probes run exactly as
        # deployed (filtering, per-CPU buffer fill, path read) but the ring-buffer submit is
        # disabled, so no event reaches user space.  Isolates the in-kernel probe cost.
        pat = "events.ringbuf_output(data, sizeof(struct data_t), 0) < 0"
        n_pat = src.count(pat)
        if n_pat == 0:
            sys.exit("[sensor_only] NO-SUBMIT: output pattern not found in BPF source")
        src = src.replace(pat, "0 /* no-submit */")
        src = src.replace("net_events.ringbuf_output(&evt, sizeof(evt), 0);", "/* no-submit */")
        print("[sensor_only] NO-SUBMIT mode: %d VFS output calls disabled" % n_pat, flush=True)

    b = BPF(text=src)
    b.attach_kprobe(event="vfs_read", fn_name="trace_read")
    b.attach_kprobe(event="vfs_write", fn_name="trace_write")
    b.attach_kprobe(event="vfs_rename", fn_name="trace_rename")
    if not args.no_net:
        b.attach_kprobe(event="tcp_v4_connect", fn_name="trace_tcp_connect_entry")
        b.attach_kretprobe(event="tcp_v4_connect", fn_name="trace_tcp_connect_return")
        b.attach_kprobe(event="udp_sendmsg", fn_name="trace_udp_send")

    counters = {"io": 0, "net": 0}

    def on_io(ctx, data, size):
        counters["io"] += 1

    def on_net(ctx, data, size):
        counters["net"] += 1

    b["events"].open_ring_buffer(on_io)
    b["net_events"].open_ring_buffer(on_net)

    def _sig(signum, frame):
        global _exiting
        _exiting = True

    def _usr1(signum, frame):
        # ask the main loop to write fresh stats right after the current poll returns
        global _dump_now
        _dump_now = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGUSR1, _usr1)

    def read_drops():
        try:
            return sum(sum(v) for v in b["drop_count"].values())
        except Exception:
            return -1

    t0 = time.monotonic()
    write_stats(args.stats_file, build_payload(pid, counters, read_drops(), True, False, t0))
    print("[sensor_only] ready pid=%d ringbuf=%dMB net=%s" %
          (pid, args.ringbuf_mb, not args.no_net), flush=True)

    last = time.monotonic()
    try:
        while not _exiting:
            b.ring_buffer_poll(timeout=100)
            now = time.monotonic()
            if _dump_now or now - last >= args.interval:
                _dump_now = False
                write_stats(args.stats_file,
                            build_payload(pid, counters, read_drops(), True, False, t0))
                last = now
    except KeyboardInterrupt:
        pass
    finally:
        write_stats(args.stats_file,
                    build_payload(pid, counters, read_drops(), True, True, t0))
        print("[sensor_only] final io=%d net=%d drops=%d" %
              (counters["io"], counters["net"], read_drops()), flush=True)


if __name__ == "__main__":
    main()
