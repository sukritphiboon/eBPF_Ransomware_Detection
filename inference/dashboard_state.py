# dashboard_state.py
# Thread-safe shared state between eBPF main thread and Flask web thread.
# The eBPF callback writes, the web broadcaster reads at 1 Hz.

import json
import os
import threading
import time
from collections import deque


class DashboardState:
    """Shared state for the TRACE dashboard."""

    def __init__(self, update_interval=1.0, alert_log_path=None):
        self._lock = threading.Lock()
        self.update_interval = update_interval
        self._alert_log_path = alert_log_path

        # Counters (written by eBPF callback, read by web thread)
        self.total_events = 0
        self.total_hooked = 0  # all events before filter (including blacklisted)
        self.hooked_pids = set()  # unique PIDs seen by eBPF
        self.lost_events = 0
        self.start_time = time.monotonic()

        # Rate tracking (circular buffer of per-second counts)
        self._rate_buckets = deque(maxlen=10)
        self._current_bucket_count = 0
        self._current_bucket_time = int(time.monotonic())

        # Write/Read bytes tracking for rate (KB/s)
        self._prev_total_write_bytes = 0
        self._total_write_bytes = 0
        self._write_kbps = 0.0
        self._prev_total_read_bytes = 0
        self._total_read_bytes = 0
        self._read_kbps = 0.0

        # Timeline history (last 120 data points = ~2 minutes at 1 Hz)
        self._timeline = deque(maxlen=120)

        # PID snapshots (updated after each chunk inference)
        self._pid_data = {}  # pid -> dict

        # Alert history (last 200 alerts) — load from disk on startup
        self._alerts = deque(maxlen=200)
        self._load_alert_history()

        # Filtered process tracking (comm → event count)
        self._filtered_comms = {}
        # Per-PID drop counts (set by main loop from BPF map)
        self.drop_by_pid = {}  # {pid: count}
        # Snapshot toggle (set by alert_handler reference)
        self.snapshot_enabled = False

        # Runtime whitelist (shared with web_server via reference)
        self.runtime_whitelist = set()  # set of bytes (process names)

    def _load_alert_history(self):
        """Load previous alerts from jsonl file on startup."""
        if not self._alert_log_path or not os.path.exists(self._alert_log_path):
            return
        try:
            with open(self._alert_log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        self._alerts.append(record)
                    except json.JSONDecodeError:
                        continue
            if self._alerts:
                print(f"[SYS] Loaded {len(self._alerts)} previous alerts from {self._alert_log_path}")
        except Exception as e:
            print(f"[WARN] Could not load alert history: {e}")

    def record_hooked(self, pid):
        """Called for EVERY eBPF event before filtering. Must be fast."""
        self.total_hooked += 1
        if len(self.hooked_pids) < 10000:
            self.hooked_pids.add(pid)

    def record_event(self):
        """Called per eBPF event that passes filter. Must be fast."""
        self.total_events += 1
        self._current_bucket_count += 1

        # Rotate bucket every second
        now_sec = int(time.monotonic())
        if now_sec != self._current_bucket_time:
            self._rate_buckets.append(self._current_bucket_count)
            self._current_bucket_count = 0
            self._current_bucket_time = now_sec

    def record_filtered(self, comm):
        """Called when an event is filtered by blacklist/whitelist."""
        if len(self._filtered_comms) < 500:
            self._filtered_comms[comm] = self._filtered_comms.get(comm, 0) + 1
        elif comm in self._filtered_comms:
            self._filtered_comms[comm] += 1

    def record_write_bytes(self, nbytes):
        """Called per write event to accumulate total write bytes."""
        self._total_write_bytes += nbytes

    def record_read_bytes(self, nbytes):
        """Called per read event to accumulate total read bytes."""
        self._total_read_bytes += nbytes

    def record_lost(self, count):
        """Called when ringbuf drops are detected via BPF drop_count array."""
        self.lost_events += count

    def update_pid(self, pid, comm, prob, event_count, chunk_count,
                   write_bytes, elapsed, alerted,
                   ppid=0, read_count=0, write_count=0, rename_count=0,
                   consecutive_high=0, suppressed=False,
                   connections=None, dns_queries=None):
        """Called after each chunk inference or network event."""
        existing = self._pid_data.get(pid, {})
        self._pid_data[pid] = {
            "pid": pid,
            "ppid": ppid,
            "comm": comm,
            "prob": round(prob, 4),
            "events": event_count,
            "chunks": chunk_count,
            "write_mb": round(write_bytes / (1024 * 1024), 2),
            "elapsed": round(elapsed, 2),
            "alerted": alerted,
            "consecutive_high": consecutive_high,
            "suppressed": suppressed,
            "read_count": read_count,
            "write_count": write_count,
            "rename_count": rename_count,
            "connections": connections or existing.get("connections", []),
            "dns_queries": dns_queries or existing.get("dns_queries", []),
        }

    def remove_pid(self, pid):
        """Called on process exit."""
        self._pid_data.pop(pid, None)

    def record_alert(self, record):
        """Called when an alert fires. record is a dict from AlertHandler."""
        with self._lock:
            self._alerts.appendleft(record)

    def get_alerts(self):
        """Return list of alert dicts (most recent first)."""
        with self._lock:
            return list(self._alerts)

    def snapshot(self):
        """Return JSON-serializable snapshot of entire state.

        Called by the web broadcaster at ~1 Hz.
        """
        uptime = time.monotonic() - self.start_time
        hours = int(uptime // 3600)
        minutes = int((uptime % 3600) // 60)
        seconds = int(uptime % 60)

        # Events per second (average of last N buckets)
        buckets = list(self._rate_buckets)
        rate = sum(buckets) / max(len(buckets), 1) if buckets else 0

        # Sort PIDs by probability descending
        pids = sorted(self._pid_data.values(),
                      key=lambda x: x["prob"], reverse=True)

        # Top PID by probability
        top_pid = pids[0] if pids else None
        max_prob = top_pid["prob"] if top_pid else 0.0

        # Resource usage of TRACE process
        try:
            _pid = os.getpid()
            # RSS from /proc
            rss_kb = 0
            with open(f"/proc/{_pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                        break
            # CPU from /proc/self/stat (field 14=utime, 15=stime in clock ticks)
            with open(f"/proc/{_pid}/stat", "r") as f:
                fields = f.read().split(")")[-1].split()
                # fields[11]=utime, fields[12]=stime (0-indexed after comm)
                clk_tck = os.sysconf("SC_CLK_TCK")
                cpu_user = round(int(fields[11]) / clk_tck, 2)
                cpu_sys = round(int(fields[12]) / clk_tck, 2)
        except Exception:
            rss_kb = 0
            cpu_user = 0.0
            cpu_sys = 0.0

        # Compute write/read rate (MB/s) from delta
        write_delta = self._total_write_bytes - self._prev_total_write_bytes
        self._write_mbps = round(write_delta / (1024 * 1024) / max(self.update_interval, 0.1), 2)
        self._prev_total_write_bytes = self._total_write_bytes
        read_delta = self._total_read_bytes - self._prev_total_read_bytes
        self._read_mbps = round(read_delta / (1024 * 1024) / max(self.update_interval, 0.1), 2)
        self._prev_total_read_bytes = self._total_read_bytes

        # Find top writer/reader by delta since last snapshot
        new_write_counts = {p["pid"]: p.get("write_count", 0) for p in pids}
        new_read_counts = {p["pid"]: p.get("read_count", 0) for p in pids}
        prev_w = getattr(self, '_prev_write_counts', {})
        prev_r = getattr(self, '_prev_read_counts', {})
        write_deltas = {pid: new_write_counts[pid] - prev_w.get(pid, 0) for pid in new_write_counts}
        read_deltas = {pid: new_read_counts[pid] - prev_r.get(pid, 0) for pid in new_read_counts}
        self._prev_write_counts = new_write_counts
        self._prev_read_counts = new_read_counts
        pid_map = {p["pid"]: p for p in pids}
        top_w_pid = max(write_deltas, key=write_deltas.get) if write_deltas else None
        top_r_pid = max(read_deltas, key=read_deltas.get) if read_deltas else None
        top_writer = pid_map.get(top_w_pid) if top_w_pid and write_deltas.get(top_w_pid, 0) > 0 else None
        top_reader = pid_map.get(top_r_pid) if top_r_pid and read_deltas.get(top_r_pid, 0) > 0 else None

        # Record timeline point
        self._timeline.append({
            "t": round(uptime, 1),
            "rate": round(rate, 1),
            "pids": len(self._pid_data),
            "max_prob": round(max_prob, 4),
            "write_mbps": self._write_mbps,
            "read_mbps": self._read_mbps,
            "top_writer_pid": top_writer["pid"] if top_writer and top_writer.get("write_count", 0) > 0 else None,
            "top_writer_comm": top_writer["comm"] if top_writer and top_writer.get("write_count", 0) > 0 else None,
            "top_reader_pid": top_reader["pid"] if top_reader and top_reader.get("read_count", 0) > 0 else None,
            "top_reader_comm": top_reader["comm"] if top_reader and top_reader.get("read_count", 0) > 0 else None,
            "cpu_pct": round((cpu_user + cpu_sys) / max(uptime, 0.1) * 100
                             / max(os.cpu_count() or 1, 1), 1),
            "top_pid": top_pid["pid"] if top_pid else None,
            "top_comm": top_pid["comm"] if top_pid else None,
            "lost": self.lost_events,
            "alerts": len(self._alerts),
            "rss_mb": round(rss_kb / 1024, 1),
        })

        with self._lock:
            alerts = list(self._alerts)

        return {
            "snapshot_enabled": self.snapshot_enabled,
            "total_events": self.total_events,
            "total_hooked": self.total_hooked,
            "hooked_pids": len(self.hooked_pids),
            "lost_events": self.lost_events,
            "rate": round(rate, 1),
            "uptime": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            "uptime_sec": round(uptime, 1),
            "active_pids": len(self._pid_data),
            "alert_count": len(alerts),
            "has_active_alert": any(p.get("alerted") for p in pids),
            "processes": pids[:100],
            "alerts": alerts[:50],
            "filtered_processes": sorted(
                [{"comm": c, "events": n} for c, n in self._filtered_comms.items()],
                key=lambda x: x["events"], reverse=True,
            )[:20],
            "filtered_total": self.total_hooked - self.total_events,
            "drop_by_pid": sorted(
                [{"pid": pid, "comm": self._pid_data.get(pid, {}).get("comm", f"PID={pid}"), "drops": count}
                 for pid, count in self.drop_by_pid.items()],
                key=lambda x: x["drops"], reverse=True,
            )[:20],
            "timeline": list(self._timeline),
            "resources": {
                "rss_mb": round(rss_kb / 1024, 1),
                "cpu_user": cpu_user,
                "cpu_sys": cpu_sys,
                "cpu_total": round(cpu_user + cpu_sys, 2),
                # CPU% = (cpu_time / uptime) * 100 / n_cores → single-core equivalent
                "cpu_pct": round((cpu_user + cpu_sys) / max(uptime, 0.1) * 100
                                 / max(os.cpu_count() or 1, 1), 1),
                "cpu_cores": os.cpu_count() or 1,
            },
        }
