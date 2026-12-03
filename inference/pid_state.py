# pid_state.py
# Per-PID state management for TRACE real-time inference.
# Tracks token buffer, LSTM hidden state, and detection status per process.

import time


class PIDState:
    """State for one monitored process."""

    __slots__ = [
        "pid", "comm",
        # Tokenizer state
        "token_buffer", "prev_ts", "last_read_map",
        # LSTM state
        "hidden",
        # Detection state
        "prob", "event_count", "chunk_count",
        "alerted", "alert_bytes",
        "consecutive_high",  # consecutive chunks above threshold
        "suppressed",  # heuristics rejected this process
        # Lifecycle
        "first_seen", "last_seen",
        # Byte tracking for MBD3
        "write_bytes_total",
        # I/O counters
        "read_count", "write_count", "rename_count",
        # Path tracking for heuristics
        "paths_written",
        "paths_read",
        # Process tree
        "ppid",
        # Network activity
        "connections",  # list of {ip, port, ts}
        "dns_queries",  # list of {ip, ts}
    ]

    def __init__(self, pid, comm, ts_sec):
        self.pid = pid
        self.comm = comm
        self.token_buffer = []
        self.prev_ts = ts_sec
        self.last_read_map = {}  # path -> (offset, end) for CLEAR-style WaR
        self.hidden = None
        self.prob = 0.0
        self.event_count = 0
        self.chunk_count = 0
        self.alerted = False
        self.alert_bytes = 0
        self.consecutive_high = 0
        self.suppressed = False
        self.first_seen = ts_sec
        self.last_seen = ts_sec
        self.write_bytes_total = 0
        self.read_count = 0
        self.write_count = 0
        self.rename_count = 0
        self.paths_written = set()
        self.paths_read = set()
        self.ppid = 0
        self.connections = []   # [{ip, port, ts}]
        self.dns_queries = []   # [{ip, ts}]


class PIDStateManager:
    """Manages per-PID state for all monitored processes."""

    def __init__(self, stale_timeout=120.0):
        self._states = {}  # pid -> PIDState
        self._stale_timeout = stale_timeout
        self._last_cleanup = time.monotonic()
        self.total_created = 0
        self.total_removed = 0

    def get_or_create(self, pid, comm, ts_sec):
        """Get existing state or create new one for a PID."""
        ps = self._states.get(pid)
        if ps is None:
            ps = PIDState(pid, comm, ts_sec)
            self._states[pid] = ps
            self.total_created += 1
        else:
            ps.last_seen = ts_sec
        return ps

    def remove(self, pid):
        """Remove PID state (called on process exit)."""
        if pid in self._states:
            del self._states[pid]
            self.total_removed += 1

    def cleanup_stale(self, now_mono=None):
        """Remove PIDs that haven't been seen for stale_timeout seconds.

        Called periodically from main loop (not per event).
        Uses monotonic clock since kernel timestamps may differ.
        """
        if now_mono is None:
            now_mono = time.monotonic()

        if now_mono - self._last_cleanup < 30.0:
            return 0

        self._last_cleanup = now_mono
        stale_pids = []
        for pid, ps in self._states.items():
            # Use monotonic approximation: if no events for stale_timeout
            # we check /proc/{pid}/stat existence as fallback
            try:
                with open(f"/proc/{pid}/stat", "r"):
                    pass
            except (FileNotFoundError, PermissionError):
                stale_pids.append(pid)

        for pid in stale_pids:
            del self._states[pid]
            self.total_removed += 1

        return len(stale_pids)

    @property
    def active_count(self):
        return len(self._states)

    def get_stats(self):
        """Return summary stats for logging."""
        return {
            "active_pids": self.active_count,
            "total_created": self.total_created,
            "total_removed": self.total_removed,
        }

    def snapshot_all(self):
        """Return list of dicts for all active PIDs (for dashboard)."""
        return [
            {
                "pid": ps.pid,
                "ppid": ps.ppid,
                "comm": ps.comm,
                "prob": round(ps.prob, 4),
                "events": ps.event_count,
                "chunks": ps.chunk_count,
                "alerted": ps.alerted,
                "write_mb": round(ps.write_bytes_total / (1024 * 1024), 2),
                "elapsed": round(ps.last_seen - ps.first_seen, 2),
                "read_count": ps.read_count,
                "write_count": ps.write_count,
                "rename_count": ps.rename_count,
                "connections": ps.connections[-10:],
                "dns_queries": ps.dns_queries[-10:],
            }
            for ps in self._states.values()
        ]
