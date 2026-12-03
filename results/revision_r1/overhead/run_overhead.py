#!/usr/bin/env python3
"""
run_overhead.py - sensor overhead measurement runner (Task C, revision R1).

Run on the BENIGN test VM (Ubuntu 24.04, root).  Standard library only.

It measures three conditions:
    off     no eBPF program loaded (baseline)
    sensor  sensor_only.py: deployed BPF program + ring buffers drained by an empty callback
    full    the deployed service code (inference/trace_dashboard.py): sensor + tokenizer
            + muLSTM + heuristics + Flask dashboard, started from a COPY of
            /etc/trace/trace.yaml with two edits that do not touch the detection computation:
            alert.action -> "log" (the detector can never suspend a benchmark process) and
            alert.log_file -> a file inside the results folder (the real alert log stays clean).

Phases:
    main      conditions x workloads x repeats (slowdown, CPU, memory, event loss)
    sweep     fixed event rates (fio --rate_iops) to find where events start to be lost
    bpfstats  kernel.bpf_stats_enabled=1, per-hook cost in ns per call (bpftool)

What this script touches:  /proc, /sys/fs/bpf-related bpftool queries, the scratch directory
(--scratch), a read of /usr/share/doc, a temporary yaml in the results folder, the
systemd service "trace" (stopped for the measurement, restarted at the end if it was
active) and sysctl kernel.bpf_stats_enabled (restored at the end).
It never executes or reads any sample under a malware directory.

Usage:
    sudo python3 run_overhead.py --smoke          # about 10-15 minutes, 1 repeat, checks the setup
    sudo python3 run_overhead.py                  # full campaign
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ["off", "sensor", "full"]
FORBIDDEN_SCRATCH_WORDS = ("ransomware", "malware", "mw_samples", "/benign/data")
SENTINEL = ".overhead_scratch"      # clean_scratch only ever empties a directory that has this file

PARAMS = {
    "full": dict(
        reps=6, fio_seq_size="1G", randrw_size="200M", randrw_runtime=30,
        idle_s=45, tar_loops=3, rsync_loops=3, sim_s=120,
        sweep_rates=[1000, 2000, 5000, 10000, 20000, 40000, 80000],
        sweep_runtime=30, sweep_reps=1, stats_reps=3, stats_runtime=30,
        settle_s=5, gap_s=5,
        quiet_wait_max_s=1500, quiet_need_s=120,
    ),
    "smoke": dict(
        reps=1, fio_seq_size="64M", randrw_size="64M", randrw_runtime=5,
        idle_s=8, tar_loops=1, rsync_loops=1, sim_s=20,
        sweep_rates=[2000, 20000],
        sweep_runtime=5, sweep_reps=1, stats_reps=1, stats_runtime=5,
        settle_s=3, gap_s=2,
        quiet_wait_max_s=900, quiet_need_s=60,
    ),
}

# Disk guard: the first smoke run on the test VM filled the root filesystem (background
# snap/apt/journal activity on a nearly full disk), killed the service under test and made
# every later number meaningless.  The campaign now refuses to start, and stops, instead.
MIN_ROOT_FREE_MB = 150
MIN_SCRATCH_FREE_MB = 1200
QUIET_LOAD_THRESHOLD = 0.5     # loadavg1 must stay below this for quiet_need_s seconds

PROG_NAME_PREFIXES = ("trace_", "tracepoint__sch")
MAP_NAMES_OF_INTEREST = ("events", "net_events", "drop_count", "drop_by_pid",
                         "data_buffer", "tcp_connect_soc")


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def run_cmd(cmd, timeout=None, input_text=None):
    """Return (returncode, stdout, stderr); never raises for non-zero exit."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout, input=input_text)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", "not found: %s" % cmd[0]
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ""
        return 124, out or "", "timeout after %ss" % timeout


def read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return default


def file_sha256(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def sha256_text(txt):
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def rotate_order(rep):
    k = rep % len(CONDS)
    return CONDS[k:] + CONDS[:k]


# ----------------------------------------------------------------------------
# /proc readers
# ----------------------------------------------------------------------------
def read_cpu_stat():
    parts = read_text("/proc/stat").splitlines()[0].split()[1:]
    keys = ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"]
    vals = [int(x) for x in parts[:8]]
    return dict(zip(keys, vals))


def cpu_delta_pct(a, b):
    d = {k: b[k] - a[k] for k in a}
    total = sum(d.values())
    if total <= 0:
        return None
    idle = d["idle"] + d["iowait"]
    return {
        "busy_pct": 100.0 * (total - idle) / total,
        "iowait_pct": 100.0 * d["iowait"] / total,
        "steal_pct": 100.0 * d["steal"] / total,
    }


def proc_cpu_seconds(pid):
    """(utime, stime) of the whole thread group, in seconds; None if gone."""
    if not pid:
        return None
    try:
        fields = read_text("/proc/%d/stat" % pid).rsplit(")", 1)[-1].split()
        tck = os.sysconf("SC_CLK_TCK")
        return int(fields[11]) / tck, int(fields[12]) / tck
    except Exception:
        return None


def proc_mem_kb(pid):
    out = {"rss_kb": None, "hwm_kb": None}
    if not pid:
        return out
    for line in read_text("/proc/%d/status" % pid).splitlines():
        if line.startswith("VmRSS:"):
            out["rss_kb"] = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            out["hwm_kb"] = int(line.split()[1])
    return out


def loadavg1():
    try:
        return float(read_text("/proc/loadavg").split()[0])
    except Exception:
        return None


def canary_ms():
    """Fixed single-thread CPU job. If the host is busy (e.g. another job on the
    laptop), this takes longer; the analyzer reports its spread per condition."""
    t = time.perf_counter()
    x = 0
    for i in range(2_000_000):
        x += (i * i) % 7
    return (time.perf_counter() - t) * 1000.0


def drop_caches():
    run_cmd(["sync"], timeout=120)
    try:
        with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
            f.write("3\n")
    except Exception:
        pass


class DiskGuard(RuntimeError):
    """A filesystem the campaign depends on is nearly full; retrying is pointless."""


def free_mb(path):
    try:
        return int(shutil.disk_usage(path).free / 1048576)
    except OSError:
        return None


def disk_guard(ctx):
    """Raise DiskGuard if / or the scratch filesystem is nearly full.  Returns (root, scratch) free MB."""
    root, scr = free_mb("/"), free_mb(ctx.scratch)
    if root is not None and root < MIN_ROOT_FREE_MB:
        raise DiskGuard("root filesystem has only %d MB free (< %d MB): stopping so the service "
                        "and logs cannot fail in the middle of a measurement" % (root, MIN_ROOT_FREE_MB))
    if scr is not None and scr < MIN_SCRATCH_FREE_MB:
        raise DiskGuard("scratch filesystem has only %d MB free (< %d MB)" % (scr, MIN_SCRATCH_FREE_MB))
    return root, scr


def top_cpu_lines(n=6):
    rc, out, _ = run_cmd(["ps", "-eo", "pcpu,pid,etime,comm", "--sort=-pcpu"], timeout=10)
    return out.splitlines()[:n + 1] if rc == 0 else []


def wait_for_quiet(max_wait_s, need_s, thresh=QUIET_LOAD_THRESHOLD):
    """Block until loadavg1 has stayed below `thresh` for `need_s` seconds, or max_wait_s passes.
    A freshly booted VM runs snap/apt/fwupd maintenance for several minutes; measuring during
    that burst mixes its cost into every condition.  Returns a dict for the results file."""
    t0 = time.monotonic()
    quiet_since = None
    last = None
    while True:
        last = loadavg1()
        now = time.monotonic()
        if last is not None and last < thresh:
            quiet_since = quiet_since if quiet_since is not None else now
            if now - quiet_since >= need_s:
                return {"ok": True, "waited_s": round(now - t0, 1), "loadavg1": last}
        else:
            quiet_since = None
        if now - t0 >= max_wait_s:
            return {"ok": False, "waited_s": round(now - t0, 1), "loadavg1": last,
                    "top_cpu": top_cpu_lines()}
        time.sleep(5.0)


class Sampler(threading.Thread):
    """1 Hz sampler: system CPU busy %, process CPU %, RSS. Uses /proc only."""

    def __init__(self, pid, interval=1.0):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop_ev = threading.Event()
        self.samples = []

    def run(self):
        t0 = time.monotonic()
        prev_t = t0
        prev_cpu = read_cpu_stat()
        prev_pc = proc_cpu_seconds(self.pid)
        while not self.stop_ev.wait(self.interval):
            t = time.monotonic()
            cpu = read_cpu_stat()
            d = cpu_delta_pct(prev_cpu, cpu)
            s = {"t": round(t - t0, 2)}
            if d:
                s["sys_busy_pct"] = round(d["busy_pct"], 2)
            pc = proc_cpu_seconds(self.pid)
            if pc and prev_pc and t > prev_t:
                s["proc_cpu_pct"] = round(
                    ((pc[0] + pc[1]) - (prev_pc[0] + prev_pc[1])) / (t - prev_t) * 100.0, 2)
            m = proc_mem_kb(self.pid)
            if m["rss_kb"] is not None:
                s["rss_kb"] = m["rss_kb"]
            self.samples.append(s)
            prev_t, prev_cpu, prev_pc = t, cpu, pc

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=5)


# ----------------------------------------------------------------------------
# bpftool helpers (optional: everything degrades to None when bpftool is missing)
# ----------------------------------------------------------------------------
def bpftool_json(args, timeout=30):
    rc, out, _ = run_cmd(["bpftool", "-j"] + args, timeout=timeout)
    if rc != 0:
        return None
    try:
        return json.loads(out)
    except Exception:
        return None


def _decode_value(v):
    """Decode one per-CPU value from bpftool JSON: int, '0x..' strings or byte list."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        try:
            return int(v, 0)
        except ValueError:
            return 0
    if isinstance(v, list) and v:
        try:
            if all(isinstance(x, str) for x in v):
                bs = bytes(int(x, 16) for x in v)
            else:
                bs = bytes(int(x) & 0xFF for x in v)
            return int.from_bytes(bs[:8], "little")
        except Exception:
            return 0
    return 0


def sum_percpu_dump(dump):
    total = 0
    for ent in dump or []:
        e = ent.get("formatted", ent) if isinstance(ent, dict) else {}
        if "values" in e:
            for pv in e["values"]:
                total += _decode_value(pv.get("value") if isinstance(pv, dict) else pv)
        elif "value" in e:
            total += _decode_value(e["value"])
    return total


def bpf_map_newest(name):
    maps = bpftool_json(["map", "show"])
    if not maps:
        return None
    c = [m for m in maps if m.get("name") == name]
    return max(c, key=lambda m: m.get("id", 0)) if c else None


def bpf_drop_total():
    m = bpf_map_newest("drop_count")
    if not m:
        return None
    d = bpftool_json(["map", "dump", "id", str(m["id"])])
    return None if d is None else sum_percpu_dump(d)


def bpf_maps_info():
    maps = bpftool_json(["map", "show"]) or []
    out = []
    for m in maps:
        if m.get("name") in MAP_NAMES_OF_INTEREST:
            out.append({k: m.get(k) for k in ("id", "name", "type", "max_entries",
                                               "bytes_memlock", "bytes_key", "bytes_value")})
    return out


def bpf_prog_stats():
    progs = bpftool_json(["prog", "show"]) or []
    out = {}
    for p in progs:
        n = p.get("name", "")
        if n.startswith(PROG_NAME_PREFIXES):
            out[p["id"]] = {"name": n, "run_cnt": p.get("run_cnt", 0),
                            "run_time_ns": p.get("run_time_ns", 0),
                            "recursion_misses": p.get("recursion_misses", 0)}
    return out


def prog_stats_delta(pre, post):
    agg = {}
    for pid_, b in post.items():
        a = pre.get(pid_)
        if not a:
            continue
        d = agg.setdefault(b["name"], {"run_cnt": 0, "run_time_ns": 0, "recursion_misses": 0})
        d["run_cnt"] += b["run_cnt"] - a["run_cnt"]
        d["run_time_ns"] += b["run_time_ns"] - a["run_time_ns"]
        d["recursion_misses"] += b.get("recursion_misses", 0) - a.get("recursion_misses", 0)
    for n, d in agg.items():
        d["ns_per_call"] = (d["run_time_ns"] / d["run_cnt"]) if d["run_cnt"] > 0 else None
    return agg


# ----------------------------------------------------------------------------
# fio parsing
# ----------------------------------------------------------------------------
def parse_fio(out):
    i = out.find("{")
    d = json.loads(out[i:])
    j = d["jobs"][0]
    res = {"fio_job_runtime_ms": j.get("job_runtime")}
    for k in ("read", "write"):
        s = j.get(k, {}) or {}
        if not s.get("io_bytes") and not s.get("iops"):
            continue
        res[k + "_iops"] = s.get("iops")
        res[k + "_bw_kib"] = s.get("bw")
        cl = s.get("clat_ns", {}) or {}
        if cl.get("mean") is not None:
            res[k + "_clat_mean_us"] = cl["mean"] / 1000.0
        pc = cl.get("percentile", {}) or {}
        for key, tag in (("99.000000", "p99"), ("99.900000", "p999")):
            if key in pc:
                res["%s_clat_%s_us" % (k, tag)] = pc[key] / 1000.0
    return res


# ----------------------------------------------------------------------------
# conditions
# ----------------------------------------------------------------------------
_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_status(port, timeout=10):
    try:
        with _NOPROXY.open("http://127.0.0.1:%d/api/status" % port, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def make_overhead_yaml(src_text, log_file=None):
    """Edits that do not touch the detection computation:
    1) alert.action -> log, so the detector can never suspend/kill a benchmark process;
    2) alert.snapshot_enabled -> false (the service default is true when the key is missing,
       which could start a Timeshift snapshot on an alert);
    3) (optional) alert.log_file -> a file inside the results folder, so the real
       /var/log/trace alert log and trace.log are not polluted by the measurement."""
    out = re.sub(r"(?m)^([ \t]*action:[ \t]*)\S+", r"\1log", src_text)
    if re.search(r"(?m)^[ \t]*snapshot_enabled:", out):
        out = re.sub(r"(?m)^([ \t]*snapshot_enabled:[ \t]*)\S+", r"\1false", out)
    else:
        out = re.sub(r"(?m)^([ \t]*)action:[ \t]*log([^\n]*)$",
                     lambda m: "%saction: log%s\n%ssnapshot_enabled: false" % (m.group(1), m.group(2), m.group(1)),
                     out, count=1)
    if log_file:
        out = re.sub(r"(?m)^([ \t]*log_file:[ \t]*)\S+", lambda m: m.group(1) + log_file, out)
    return out


def yaml_web_port(src_text, default=8842):
    m = re.search(r"(?m)^[ \t]*port:[ \t]*(\d+)", src_text)
    return int(m.group(1)) if m else default


def yaml_ringbuf_mb(src_text, default=16):
    """default mirrors trace_dashboard.py (16 MB when the key is missing)."""
    m = re.search(r"(?m)^[ \t]*ringbuf_size_mb:[ \t]*(\d+)", src_text)
    return int(m.group(1)) if m else default


class Cond:
    def __init__(self, name, ctx, tag):
        self.name = name
        self.ctx = ctx
        self.tag = tag
        self.proc = None
        self.pid = None
        self.stats_file = os.path.join(ctx.run_dir, "tmp_%s_stats.json" % tag)
        self.logf = None

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        t0 = time.monotonic()
        info = {"startup_s": 0.0}
        if self.name == "off":
            return info
        logpath = os.path.join(self.ctx.run_dir, "logs", "%s_%s.log" % (self.name, self.tag))
        os.makedirs(os.path.dirname(logpath), exist_ok=True)
        self.logf = open(logpath, "w", encoding="utf-8")
        if self.name == "sensor":
            if os.path.exists(self.stats_file):
                os.remove(self.stats_file)
            cmd = [self.ctx.py, os.path.join(HERE, "sensor_only.py"),
                   "--trace-dir", self.ctx.trace_dir,
                   "--ringbuf-mb", str(self.ctx.ringbuf_mb),
                   "--stats-file", self.stats_file]
            self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT)
            self.pid = self.proc.pid
            ok = self._wait(lambda: self._sensor_stats() is not None
                            and self._sensor_stats().get("ready"), 180)
        else:
            cmd = [self.ctx.py, os.path.join(self.ctx.trace_dir, "trace_dashboard.py"),
                   "--config", self.ctx.overhead_yaml]
            self.proc = subprocess.Popen(cmd, cwd=self.ctx.trace_dir, stdout=self.logf,
                                         stderr=subprocess.STDOUT)
            self.pid = self.proc.pid
            # The web server starts BEFORE the BPF program is compiled and attached, so a
            # reachable /api/status is not enough: wait for the service's own
            # "TRACE monitoring active" log line (printed after probes + ring buffers are up).
            logname = self.logf.name
            ok = self._wait(lambda: (http_status(self.ctx.port, 3) or {}).get("total_hooked")
                            is not None and "TRACE monitoring active" in read_text(logname), 300)
        info["startup_s"] = round(time.monotonic() - t0, 1)
        info["ready"] = bool(ok)
        if not ok:
            tail = read_text(self.logf.name)[-1500:]
            raise RuntimeError("condition %s did not become ready; log tail:\n%s" % (self.name, tail))
        return info

    # -- service log helpers (ALERT / SUPPRESSED lines) -----------------------
    def log_offset(self):
        try:
            return os.path.getsize(self.logf.name) if self.logf else 0
        except OSError:
            return 0

    def log_counts_since(self, offset):
        """How many 'ALERT PID' / 'SUPPRESSED PID' lines the service logged since offset.
        After a pid is alerted or suppressed the service stops enqueueing its events, so a
        run with such lines under-states the full pipeline cost."""
        if not self.logf or self.name != "full":
            return None, None
        try:
            with open(self.logf.name, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                txt = f.read()
        except OSError:
            return None, None
        return txt.count("ALERT PID="), txt.count("SUPPRESSED PID=")

    def _wait(self, pred, timeout):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.proc.poll() is not None:
                return False
            try:
                if pred():
                    return True
            except Exception:
                pass
            time.sleep(1.0)
        return False

    def stop(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=20)
        finally:
            if self.logf:
                self.logf.close()
            self.proc = None
            self.pid = None
        time.sleep(2.0)

    # -- counters ----------------------------------------------------------
    def _sensor_stats(self):
        try:
            return json.loads(read_text(self.stats_file) or "null")
        except Exception:
            return None

    def counters(self):
        if self.name == "sensor":
            s = self._fresh_sensor_stats() or {}
            return {"io_events": s.get("io_events"), "net_events": s.get("net_events"),
                    "drops_self": s.get("bpf_drops")}
        if self.name == "full":
            s = {}
            for _ in range(3):                      # a single HTTP failure must not lose a counter
                s = http_status(self.ctx.port, 10) or {}
                if s.get("total_hooked") is not None:
                    break
                time.sleep(1.0)
            return {"hooked": s.get("total_hooked"), "events": s.get("total_events"),
                    "lost_api": s.get("lost_events"), "alert_count": s.get("alert_count")}
        return {}

    def _fresh_sensor_stats(self):
        """Ask sensor_only.py (SIGUSR1) to rewrite its stats now and wait for a newer 'seq',
        so counters are not up to one interval stale."""
        before = self._sensor_stats() or {}
        s0 = before.get("seq", 0)
        if self.pid:
            try:
                os.kill(self.pid, signal.SIGUSR1)
            except OSError:
                return before
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            cur = self._sensor_stats() or {}
            if cur.get("seq", 0) > s0:
                return cur
            time.sleep(0.05)
        return before

    def drain(self, max_s=180):
        """Full pipeline only: wait until the inference worker has stopped consuming
        (total_events unchanged for 3 consecutive successful 1-second polls)."""
        if self.name != "full":
            return None
        t0 = time.monotonic()
        last, same = None, 0
        while time.monotonic() - t0 < max_s:
            s = http_status(self.ctx.port, 10) or {}
            cur = s.get("total_events")
            if cur is not None:                     # failed polls neither count as 'same' nor reset
                same = same + 1 if cur == last else 0
                last = cur
            if same >= 3:
                return round(time.monotonic() - t0 - 3.0, 1)
            time.sleep(1.0)
        return round(time.monotonic() - t0, 1)


# ----------------------------------------------------------------------------
# workloads
# ----------------------------------------------------------------------------
def ensure_scratch(scratch):
    """Create the scratch dir with a sentinel file. Refuse a mount point, a symlink, or a
    non-empty directory that was not created by this tool: clean_scratch deletes contents."""
    if os.path.islink(scratch) or os.path.ismount(scratch):
        raise RuntimeError("scratch must be a dedicated sub-directory, not a mount point/symlink: %s" % scratch)
    sentinel = os.path.join(scratch, SENTINEL)
    if os.path.isdir(scratch):
        if not os.path.exists(sentinel) and os.listdir(scratch):
            raise RuntimeError("scratch %s is not empty and has no %s file; use a new empty directory"
                               % (scratch, SENTINEL))
    else:
        os.makedirs(scratch)
    with open(sentinel, "w", encoding="utf-8") as f:
        f.write("created by run_overhead.py; contents may be deleted\n")


def clean_scratch(scratch):
    """Empty the scratch dir (only if it carries the sentinel)."""
    if not os.path.exists(os.path.join(scratch, SENTINEL)):
        raise RuntimeError("refusing to clean %s: sentinel missing" % scratch)
    for name in os.listdir(scratch):
        if name == SENTINEL:
            continue
        p = os.path.join(scratch, name)
        try:
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)
        except Exception:
            pass


def _fio(ctx, extra, timeout):
    cmd = ["fio", "--output-format=json", "--directory=" + ctx.scratch,
           "--group_reporting", "--ioengine=psync"] + extra
    rc, out, err = run_cmd(cmd, timeout=timeout)
    res = {"fio_rc": rc}
    if rc == 0:
        try:
            res.update(parse_fio(out))
        except Exception as e:
            res["fio_parse_error"] = repr(e)
    else:
        res["fio_stderr"] = err[-300:]
    return res


def wl_idle(ctx):
    time.sleep(ctx.p["idle_s"])
    return {}


def wl_fio_seq(ctx):
    return _fio(ctx, ["--name=seq", "--rw=write", "--bs=4k", "--size=" + ctx.p["fio_seq_size"],
                      "--numjobs=1", "--end_fsync=1"], timeout=900)


def wl_fio_randrw(ctx):
    rt = ctx.p["randrw_runtime"]
    return _fio(ctx, ["--name=rr", "--rw=randrw", "--bs=4k", "--size=" + ctx.p["randrw_size"],
                      "--numjobs=4", "--time_based", "--runtime=%d" % rt], timeout=rt + 300)


def make_sweep(rate):
    def wl(ctx):
        rt = ctx.p["sweep_runtime"]
        r = _fio(ctx, ["--name=sw", "--rw=write", "--bs=4k", "--size=64M", "--numjobs=1",
                       "--time_based", "--runtime=%d" % rt, "--rate_iops=%d" % rate],
                 timeout=rt + 300)
        r["target_iops"] = rate
        return r
    return wl


def wl_tar(ctx):
    loops = ctx.p["tar_loops"]
    out = os.path.join(ctx.scratch, "doc.tar")
    rcs, cmd_s = [], 0.0
    for _ in range(loops):
        t = time.monotonic()
        rc, _o, _e = run_cmd(["tar", "cf", out, "-C", "/usr/share", "doc"], timeout=900)
        cmd_s += time.monotonic() - t          # only the command; the delete is not timed
        rcs.append(rc)
        try:
            os.remove(out)
        except OSError:
            pass
    return {"loops": loops, "tar_rcs": rcs, "cmd_wall_s": round(cmd_s, 3)}


def wl_rsync(ctx):
    loops = ctx.p["rsync_loops"]
    dst = os.path.join(ctx.scratch, "rsync_dst")
    rcs, cmd_s = [], 0.0
    for _ in range(loops):
        t = time.monotonic()
        rc, _o, _e = run_cmd(["rsync", "-a", "/usr/share/doc/", dst + "/"], timeout=900)
        cmd_s += time.monotonic() - t
        rcs.append(rc)
        shutil.rmtree(dst, ignore_errors=True)
    return {"loops": loops, "rsync_rcs": rcs, "cmd_wall_s": round(cmd_s, 3)}


def wl_sim(ctx):
    s = ctx.p["sim_s"]
    rc, _o, err = run_cmd([ctx.sim_py, ctx.sim_script, "--duration", str(s), "--set", "1"],
                          timeout=s + 600)
    return {"sim_rc": rc, "sim_stderr": err[-300:] if rc else ""}


WORKLOADS = {
    "idle": wl_idle, "fio_seq": wl_fio_seq, "fio_randrw": wl_fio_randrw,
    "tar": wl_tar, "rsync": wl_rsync, "sim": wl_sim,
}


# ----------------------------------------------------------------------------
# one measured run
# ----------------------------------------------------------------------------
def snapshot(cond, with_drops=True):
    """Order matters: slow reads (bpftool, HTTP, stats file) first, then CPU counters and
    the timestamp last, so the CPU window and the timestamps describe the same instant."""
    s = {}
    s["drops_bpftool"] = bpf_drop_total() if (with_drops and cond.name != "off"
                                              and cond.ctx.have_bpftool) else None
    s["counters"] = cond.counters()
    s["mem"] = proc_mem_kb(cond.pid)
    s["cpu"] = read_cpu_stat()
    s["proc"] = proc_cpu_seconds(cond.pid)
    s["t"] = time.monotonic()
    return s


def compute_record(pre, post, win, cond_name):
    """win = post['t'] - pre['t'] (the window all deltas refer to)."""
    r = {"window_s": round(win, 3)}
    d = cpu_delta_pct(pre["cpu"], post["cpu"])
    if d:
        r.update({"sys_busy_pct": round(d["busy_pct"], 3),
                  "sys_iowait_pct": round(d["iowait_pct"], 3),
                  "sys_steal_pct": round(d["steal_pct"], 3)})
    if pre["proc"] and post["proc"] and win > 0:
        du = post["proc"][0] - pre["proc"][0]
        ds = post["proc"][1] - pre["proc"][1]
        r.update({"proc_cpu_user_s": round(du, 3), "proc_cpu_sys_s": round(ds, 3),
                  "proc_cpu_pct": round((du + ds) / win * 100.0, 3)})
    r["rss_kb_end"] = post["mem"]["rss_kb"]
    r["hwm_kb_end"] = post["mem"]["hwm_kb"]
    c0, c1 = pre["counters"], post["counters"]

    def delta(k):
        a, b = c0.get(k), c1.get(k)
        return None if a is None or b is None else b - a

    drops, src = None, None
    if pre["drops_bpftool"] is not None and post["drops_bpftool"] is not None:
        drops = post["drops_bpftool"] - pre["drops_bpftool"]
        src = "bpftool"
    r["drops_bpftool"] = drops
    consumed = None
    if cond_name == "sensor":
        r["io_events"] = delta("io_events")
        r["net_events"] = delta("net_events")
        r["drops_self"] = delta("drops_self")
        consumed = r["io_events"]
        if drops is None and r["drops_self"] is not None and r["drops_self"] >= 0:
            drops, src = r["drops_self"], "sensor_stats"
    elif cond_name == "full":
        r["hooked"] = delta("hooked")
        r["events_processed"] = delta("events")
        r["lost_api_delta"] = delta("lost_api")
        r["alerts_delta"] = delta("alert_count")
        consumed = r["hooked"]
        if drops is None and r["lost_api_delta"] is not None:
            drops, src = r["lost_api_delta"], "api_stale_up_to_30s"
    r["drops_src"] = src
    if consumed is not None and win > 0:
        r["consumed_ev_per_s"] = round(consumed / win, 1)
        if drops is not None:
            r["drops_used"] = drops
            tot = consumed + drops
            r["emitted_ev_per_s"] = round(tot / win, 1)
            # BPF ring-buffer overflow only. The full service can additionally lose events in
            # its Python queue; see 'unprocessed_pct' for that.
            r["loss_pct"] = round(100.0 * drops / tot, 4) if tot > 0 else 0.0
        if cond_name == "sensor" and r.get("proc_cpu_user_s") is not None and consumed > 0:
            r["cpu_s_per_kev"] = round((r["proc_cpu_user_s"] + r["proc_cpu_sys_s"]) / (consumed / 1000.0), 4)
    return r


def run_one(ctx, cond, phase, rep, wl_name, wl_fn, params_extra=None, with_prog_stats=False):
    clean_scratch(ctx.scratch)
    free_root, free_scr = disk_guard(ctx)          # raises DiskGuard: campaign stops, results kept
    drop_caches()
    time.sleep(1.0)
    rec = {"phase": phase, "rep": rep, "cond": cond.name, "workload": wl_name,
           "t_start": now_iso(), "loadavg1": loadavg1(),
           "root_free_mb": free_root, "scratch_free_mb": free_scr}
    if params_extra:
        rec.update(params_extra)
    rec["canary_ms"] = round(canary_ms(), 2)
    prog_pre = bpf_prog_stats() if (with_prog_stats and ctx.have_bpftool
                                    and cond.name != "off") else None
    log_off = cond.log_offset()
    pre = snapshot(cond)
    sampler = Sampler(cond.pid)
    sampler.start()
    t0 = time.monotonic()
    try:
        wl = wl_fn(ctx)
    except Exception as e:  # keep the campaign alive; the record shows the problem
        wl = {"workload_error": repr(e)}
    wall = time.monotonic() - t0
    sampler.stop()
    post = snapshot(cond)
    if prog_pre is not None:
        rec["prog_stats"] = prog_stats_delta(prog_pre, bpf_prog_stats())
    rec["wall_s"] = round(wall, 3)
    rec.update(wl)
    rec.update(compute_record(pre, post, post["t"] - pre["t"], cond.name))
    rss_pts = [x["rss_kb"] for x in sampler.samples if "rss_kb" in x]
    for m in (pre["mem"]["rss_kb"], post["mem"]["rss_kb"]):
        if m is not None:
            rss_pts.append(m)
    rec["rss_peak_sampled_kb"] = max(rss_pts) if rss_pts else None
    drain = cond.drain()
    if drain is not None:
        rec["drain_s"] = drain
        end = cond.counters()
        for src_key, dst_key in (("events", "events_processed_after_drain"),
                                 ("hooked", "hooked_after_drain")):
            a0, a1 = pre["counters"].get(src_key), end.get(src_key)
            rec[dst_key] = (a1 - a0) if (a0 is not None and a1 is not None) else None
        h, pr = rec.get("hooked_after_drain"), rec.get("events_processed_after_drain")
        if h and pr is not None:
            # events the callback saw but the inference worker never processed (Python queue
            # overflow + legitimate filters + events of pids already alerted/suppressed)
            raw = 100.0 * (h - pr) / h
            rec["unprocessed_pct_raw"] = round(raw, 4)
            # processed > hooked can only come from counters read at slightly different moments
            # (or events of a window edge); report 0 as the bound and flag clearly negative values.
            rec["unprocessed_pct"] = round(max(0.0, raw), 4)
            if raw < -1.0:
                rec["counter_inconsistent"] = True
        end_proc = proc_cpu_seconds(cond.pid)
        if end_proc and pre["proc"]:
            cpu_s = (end_proc[0] + end_proc[1]) - (pre["proc"][0] + pre["proc"][1])
            rec["proc_cpu_s_incl_drain"] = round(cpu_s, 3)
            if h:
                rec["cpu_s_per_kev"] = round(cpu_s / (h / 1000.0), 4)
        a_cnt, s_cnt = cond.log_counts_since(log_off)
        rec["alert_lines"], rec["suppressed_lines"] = a_cnt, s_cnt
    rec["samples"] = sampler.samples
    ctx.out.write(json.dumps(rec, default=str) + "\n")
    ctx.out.flush()
    prim = rec.get("write_iops") or rec.get("read_iops")
    log("  %-6s %-10s rep=%s wall=%.1fs proc_cpu=%s%% sys_busy=%s%% loss=%s%% unproc=%s%% %s" % (
        cond.name, wl_name, rep, wall, rec.get("proc_cpu_pct"), rec.get("sys_busy_pct"),
        rec.get("loss_pct"), rec.get("unprocessed_pct"), ("iops=%.0f" % prim) if prim else ""))
    if rec.get("alert_lines") or rec.get("suppressed_lines"):
        log("  NOTE: the detector flagged a benchmark process (alert=%s suppressed=%s); "
            "full-pipeline CPU of this run is under-stated" % (rec["alert_lines"], rec["suppressed_lines"]))
    clean_scratch(ctx.scratch)
    return rec


def with_block(ctx, cond_name, tag, fn):
    cond = Cond(cond_name, ctx, tag)
    log("start condition '%s' (%s)" % (cond_name, tag))
    try:
        info = cond.start()
        time.sleep(ctx.p["settle_s"])
        blk = {"phase": "block", "cond": cond_name, "tag": tag, "t_start": now_iso(), **info}
        if cond_name != "off" and ctx.have_bpftool:
            blk["bpf_maps"] = bpf_maps_info()
        m = proc_mem_kb(cond.pid)
        blk["rss_kb_ready"], blk["hwm_kb_ready"] = m["rss_kb"], m["hwm_kb"]
        ctx.out.write(json.dumps(blk, default=str) + "\n")
        ctx.out.flush()
        fn(cond)
    finally:
        cond.stop()


FAIL_COUNT = {}


def safe_block(ctx, cond_name, tag, fn):
    """Run one block; a failure is recorded and the campaign continues, unless the same
    condition has now failed twice in a row (then something is structurally wrong)."""
    try:
        with_block(ctx, cond_name, tag, fn)
        FAIL_COUNT[cond_name] = 0
    except (KeyboardInterrupt, DiskGuard):
        raise
    except Exception as e:
        FAIL_COUNT[cond_name] = FAIL_COUNT.get(cond_name, 0) + 1
        log("BLOCK FAILED (%s, %s): %s" % (cond_name, tag, str(e)[:400]))
        ctx.out.write(json.dumps({"phase": "error", "cond": cond_name, "tag": tag,
                                  "t": now_iso(), "error": str(e)[:2000]}) + "\n")
        ctx.out.flush()
        if FAIL_COUNT[cond_name] >= 2:
            raise RuntimeError("condition '%s' failed twice in a row; aborting the campaign "
                               "(partial results are kept)" % cond_name)


# ----------------------------------------------------------------------------
# preflight, environment
# ----------------------------------------------------------------------------
class Ctx:
    pass


def preflight(ctx, args):
    checks = []

    def add(name, ok, msg="", critical=True):
        checks.append((name, ok, msg, critical))

    add("running as root", os.geteuid() == 0, "use sudo")
    for tool, crit in (("fio", True), ("tar", True), ("rsync", True), ("systemctl", True),
                       ("bpftool", not args.allow_no_bpftool)):
        add("tool: " + tool, shutil.which(tool) is not None,
            "sudo apt install %s" % {"bpftool": "linux-tools-common linux-tools-$(uname -r)",
                                     "fio": "fio"}.get(tool, tool), critical=crit)
    add("trace dir has bpf_program.py", os.path.exists(os.path.join(ctx.trace_dir, "bpf_program.py")),
        ctx.trace_dir)
    add("trace dir has trace_dashboard.py",
        os.path.exists(os.path.join(ctx.trace_dir, "trace_dashboard.py")), ctx.trace_dir)
    add("sensor_only.py next to runner", os.path.exists(os.path.join(HERE, "sensor_only.py")), HERE)
    add("config found", bool(ctx.cfg_text), ctx.cfg_path)
    rc, _o, e = run_cmd([ctx.py, "-c", "import bcc, torch, yaml, flask"], timeout=120)
    add("service python can import bcc/torch/yaml/flask", rc == 0, (e or "")[-200:])
    low = ctx.scratch.lower()
    add("scratch path is not near malware/benign datasets",
        not any(w in low for w in FORBIDDEN_SCRATCH_WORDS), ctx.scratch)
    try:
        ensure_scratch(ctx.scratch)
        add("scratch is a dedicated empty directory (sentinel file created)", True)
        free_gb = shutil.disk_usage(ctx.scratch).free / 1e9
        add("scratch free space >= 3 GB", free_gb >= 3.0, "%.1f GB free" % free_gb)
    except Exception as e2:
        add("scratch usable", False, repr(e2))
    add("/usr/share/doc exists", os.path.isdir("/usr/share/doc"), "")
    root = free_mb("/")
    add("root filesystem free >= %d MB" % (MIN_ROOT_FREE_MB * 3),
        root is not None and root >= MIN_ROOT_FREE_MB * 3,
        "%s MB free on /; free space first (apt-get clean, journalctl --vacuum-size=50M)" % root)
    add("guest is quiet now (loadavg1 < 0.7)", (loadavg1() or 0) < 0.7,
        "loadavg1=%s; the runner will wait for quiet after stopping the service" % loadavg1(),
        critical=False)
    if ctx.sim_script:
        add("sim script exists", os.path.exists(ctx.sim_script), ctx.sim_script)
    return checks


def other_sensor_processes():
    """Processes that would also hold the BPF probes (checked AFTER the service is stopped)."""
    rc, out, _ = run_cmd(["pgrep", "-af", "trace_dashboard.py|sensor_only.py|sensor_full.py|trace_realtime.py"])
    return [ln for ln in out.splitlines() if "pgrep" not in ln]


def capture_env(ctx, args):
    env = {"date": now_iso(), "argv": sys.argv, "params": ctx.p, "mode": ctx.mode,
           "uname": platform.uname()._asdict(), "python_runner": sys.version,
           "py_service": ctx.py, "trace_dir": ctx.trace_dir, "scratch": ctx.scratch,
           "cfg_path": ctx.cfg_path, "cfg_sha256": sha256_text(ctx.cfg_text),
           "cfg_text": ctx.cfg_text, "ringbuf_mb_used": ctx.ringbuf_mb, "web_port": ctx.port}
    env["nproc"] = os.cpu_count()
    for line in read_text("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            env["cpu_model"] = line.split(":", 1)[1].strip()
            break
    for line in read_text("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            env["mem_total_kb"] = int(line.split()[1])
    env["os_release"] = read_text("/etc/os-release")[:400]
    env["virt"] = run_cmd(["systemd-detect-virt"])[1].strip()
    env["fio_version"] = run_cmd(["fio", "--version"])[1].strip()
    env["bpftool_version"] = run_cmd(["bpftool", "version"])[1].strip()[:200]
    env["bpf_stats_enabled_before"] = read_text("/proc/sys/kernel/bpf_stats_enabled").strip()
    # background maintenance state (it disturbed the first smoke run): recorded, never changed here
    env["background"] = {
        "apt_timers": run_cmd(["systemctl", "is-active", "apt-daily.timer",
                               "apt-daily-upgrade.timer"], timeout=15)[1].split(),
        "snap_refresh_hold": (run_cmd(["snap", "refresh", "--time"], timeout=15)[1] or "")[:300],
        "loadavg": read_text("/proc/loadavg").strip(),
        "root_free_mb": free_mb("/"), "scratch_free_mb": free_mb(ctx.scratch),
        "uptime_s": read_text("/proc/uptime").split()[0] if read_text("/proc/uptime") else None,
    }
    env["cpu_governor"] = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").strip()
    env["usr_share_doc_du"] = run_cmd(["du", "-sk", "/usr/share/doc"])[1].split("\t")[0]
    m = re.search(r"(?m)^[ \t]*checkpoint:[ \t]*(\S+)", ctx.cfg_text)
    files = {"bpf_program.py": os.path.join(ctx.trace_dir, "bpf_program.py"),
             "trace_dashboard.py": os.path.join(ctx.trace_dir, "trace_dashboard.py"),
             "sensor_only.py": os.path.join(HERE, "sensor_only.py"),
             "run_overhead.py": os.path.abspath(__file__)}
    if m:
        files["checkpoint"] = m.group(1) if os.path.isabs(m.group(1)) else os.path.join(ctx.trace_dir, m.group(1))
    env["file_sha256"] = {k: file_sha256(v) for k, v in files.items()}
    env["py_service_version"] = run_cmd([ctx.py, "--version"])[1].strip() or run_cmd([ctx.py, "--version"])[2].strip()
    return env


def estimate_minutes(ctx, phases, workloads):
    p = ctx.p
    # Start-up and drain costs measured on the test VM once it was quiet (second smoke run: 13.5
    # minutes in total, service start-up 12-16 s, sensor start-up 8-10 s, drain 3-53 s per run).
    # The first smoke run took 3x longer than planned because the VM was busy with background
    # updates and these costs were missing from the estimate.  Rough averages, not guarantees;
    # a busy VM (see the quiet gate) will take much longer.
    startup = {"off": 3, "sensor": 10, "full": 16}
    drain_full = 25
    wl_s = {"idle": p["idle_s"], "fio_seq": 25, "fio_randrw": p["randrw_runtime"] + 5,
            "tar": 10 * p["tar_loops"], "rsync": 12 * p["rsync_loops"], "sim": p["sim_s"] + 10}
    base = sum(wl_s.get(w, 20) + p["gap_s"] + 4 for w in workloads)
    tot = float(p.get("quiet_need_s", 0))
    if "main" in phases:
        for c in CONDS:
            tot += p["reps"] * (base + startup[c] + (drain_full * len(workloads) if c == "full" else 0))
    if "sweep" in phases:
        n = len(p["sweep_rates"])
        for c in CONDS:
            tot += p["sweep_reps"] * (n * (p["sweep_runtime"] + p["gap_s"] + 10) + startup[c]
                                      + (drain_full * n if c == "full" else 0))
    if "bpfstats" in phases:
        for c in ("sensor", "full"):
            tot += p["stats_reps"] * (p["stats_runtime"] + 10 + startup[c]
                                      + (drain_full if c == "full" else 0))
    return tot / 60.0


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="eBPF sensor overhead campaign (benign VM only)")
    ap.add_argument("--smoke", action="store_true", help="short check run (1 repeat)")
    ap.add_argument("--trace-dir", default="/opt/trace")
    ap.add_argument("--config", default="/etc/trace/trace.yaml")
    ap.add_argument("--py", default="/opt/trace/venv/bin/python3",
                    help="python that has bcc/torch/yaml/flask (the service interpreter)")
    ap.add_argument("--scratch", default="/media/nattatiya/512GB/fio_scratch/overhead_run",
                    help="empty directory for benchmark files (needs >= 3 GB free)")
    ap.add_argument("--out", default=None, help="results folder (default runs/<timestamp>)")
    ap.add_argument("--phases", default="main,sweep,bpfstats")
    ap.add_argument("--workloads", default="idle,fio_seq,fio_randrw,tar,rsync")
    ap.add_argument("--sim-script", default=None,
                    help="optional: path to benign_linux_workload.py (adds workload 'sim')")
    ap.add_argument("--sim-py", default="python3")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--allow-noisy", action="store_true",
                    help="do not wait for the guest to become quiet (loadavg1 < %.1f for a while) "
                         "before measuring; results will be noisier" % QUIET_LOAD_THRESHOLD)
    ap.add_argument("--allow-no-bpftool", action="store_true",
                    help="continue without bpftool (drop counts then come from weaker sources and "
                         "the per-hook cost phase is skipped)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    ctx = Ctx()
    ctx.mode = "smoke" if args.smoke else "full"
    ctx.p = dict(PARAMS[ctx.mode])
    if args.reps:
        ctx.p["reps"] = args.reps
    ctx.trace_dir, ctx.py = args.trace_dir, args.py
    ctx.scratch = os.path.abspath(args.scratch)
    ctx.sim_script, ctx.sim_py = args.sim_script, args.sim_py
    ctx.cfg_path = args.config if os.path.exists(args.config) else os.path.join(args.trace_dir, "trace.yaml")
    ctx.cfg_text = read_text(ctx.cfg_path)
    ctx.ringbuf_mb = yaml_ringbuf_mb(ctx.cfg_text)
    ctx.port = yaml_web_port(ctx.cfg_text)
    ctx.have_bpftool = shutil.which("bpftool") is not None
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    if ctx.sim_script and "sim" not in workloads:
        workloads.append("sim")
    for w in workloads:
        if w not in WORKLOADS:
            sys.exit("unknown workload: %s" % w)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else "")
    ctx.run_dir = os.path.abspath(args.out or os.path.join(HERE, "runs", stamp))

    checks = preflight(ctx, args)
    print("\nPreflight")
    bad = False
    for name, ok, msg, crit in checks:
        flag = "ok " if ok else ("FAIL" if crit else "warn")
        print("  [%s] %s %s" % (flag, name, "" if ok else "- " + msg))
        bad = bad or (not ok and crit)
    if bad:
        sys.exit("\nPreflight failed. Fix the FAIL items and run again. Nothing was started.")

    est = estimate_minutes(ctx, phases, workloads)
    print("\nPlan: mode=%s phases=%s workloads=%s reps=%d" % (ctx.mode, phases, workloads, ctx.p["reps"]))
    print("      ring buffer for sensor_only = %d MB (read from %s)" % (ctx.ringbuf_mb, ctx.cfg_path))
    print("      scratch = %s" % ctx.scratch)
    print("      results = %s" % ctx.run_dir)
    print("      rough duration = %.0f minutes (estimate only)" % est)
    print("      will STOP service 'trace' now and restart it at the end if it was active")
    print("      will set kernel.bpf_stats_enabled=1 only in phase bpfstats, then restore it")
    print("      will NOT execute or read any malware sample")
    if not args.yes:
        if input("\nType 'yes' to start: ").strip().lower() != "yes":
            sys.exit("cancelled")

    os.makedirs(ctx.run_dir, exist_ok=True)
    ctx.out = open(os.path.join(ctx.run_dir, "records.jsonl"), "w", encoding="utf-8")
    with open(os.path.join(ctx.run_dir, "env.json"), "w", encoding="utf-8") as f:
        json.dump(capture_env(ctx, args), f, indent=1)
    ctx.overhead_yaml = os.path.join(ctx.run_dir, "trace_overhead.yaml")
    with open(ctx.overhead_yaml, "w", encoding="utf-8") as f:
        f.write(make_overhead_yaml(ctx.cfg_text,
                                   log_file=os.path.join(ctx.run_dir, "service_logs", "alerts.jsonl")))

    service_was_active = run_cmd(["systemctl", "is-active", "trace"])[1].strip() == "active"
    bpf_stats_before = read_text("/proc/sys/kernel/bpf_stats_enabled").strip() or "0"

    def set_bpf_stats(v):
        try:
            with open("/proc/sys/kernel/bpf_stats_enabled", "w", encoding="utf-8") as f:
                f.write("%d\n" % v)
        except Exception as e:
            log("could not set bpf_stats_enabled: %r" % e)

    def _terminate(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGHUP, _terminate)

    try:
        if service_was_active:
            log("stopping service 'trace'")
            run_cmd(["systemctl", "stop", "trace"], timeout=120)
            time.sleep(3)
        others = other_sensor_processes()
        if others:
            raise RuntimeError("another sensor process is still running, stop it first: %s"
                               % "; ".join(others)[:300])
        set_bpf_stats(0)
        clean_scratch(ctx.scratch)

        if args.allow_noisy:
            q = {"ok": None, "skipped": True, "loadavg1": loadavg1()}
        else:
            log("waiting for the guest to become quiet (loadavg1 < %.1f for %d s, at most %d s)"
                % (QUIET_LOAD_THRESHOLD, ctx.p["quiet_need_s"], ctx.p["quiet_wait_max_s"]))
            q = wait_for_quiet(ctx.p["quiet_wait_max_s"], ctx.p["quiet_need_s"])
        ctx.out.write(json.dumps({"phase": "quiet_gate", "t": now_iso(), **q}) + "\n")
        ctx.out.flush()
        log("quiet gate: %s" % json.dumps(q))
        if q.get("ok") is False:
            raise RuntimeError("the guest never became quiet; nothing was measured. Busiest processes:\n%s"
                               % "\n".join(q.get("top_cpu") or []))

        if "main" in phases:
            for rep in range(ctx.p["reps"]):
                log("=== main phase, repeat %d/%d, order %s ===" % (rep + 1, ctx.p["reps"], rotate_order(rep)))
                for cname in rotate_order(rep):
                    def body(cond, rep=rep):
                        for w in workloads:
                            run_one(ctx, cond, "main", rep, w, WORKLOADS[w])
                            time.sleep(ctx.p["gap_s"])
                    safe_block(ctx, cname, "main%d" % rep, body)

        if "sweep" in phases:
            for rep in range(ctx.p["sweep_reps"]):
                log("=== sweep phase, repeat %d ===" % (rep + 1))
                for cname in rotate_order(rep):
                    def body(cond, rep=rep):
                        for rate in ctx.p["sweep_rates"]:
                            run_one(ctx, cond, "sweep", rep, "sweep", make_sweep(rate),
                                    params_extra={"target_iops": rate})
                            time.sleep(ctx.p["gap_s"])
                    safe_block(ctx, cname, "sweep%d" % rep, body)

        if "bpfstats" in phases and ctx.have_bpftool:
            set_bpf_stats(1)
            try:
                for rep in range(ctx.p["stats_reps"]):
                    log("=== bpfstats phase, repeat %d ===" % (rep + 1))
                    for cname in ("sensor", "full"):
                        def body(cond, rep=rep):
                            old = ctx.p["randrw_runtime"]
                            ctx.p["randrw_runtime"] = ctx.p["stats_runtime"]
                            try:
                                run_one(ctx, cond, "bpfstats", rep, "fio_randrw", wl_fio_randrw,
                                        with_prog_stats=True)
                            finally:
                                ctx.p["randrw_runtime"] = old
                        safe_block(ctx, cname, "stats%d" % rep, body)
            finally:
                set_bpf_stats(0)
        elif "bpfstats" in phases:
            log("bpftool missing: phase bpfstats skipped")
    except KeyboardInterrupt:
        log("interrupted by user; partial results are kept")
    except DiskGuard as e:
        log("ABORT (disk guard): %s" % e)
        log("partial results are kept; the service will be restarted if it was active")
    finally:
        set_bpf_stats(int(bpf_stats_before) if bpf_stats_before.isdigit() else 0)
        if service_was_active:
            log("restarting service 'trace'")
            run_cmd(["systemctl", "start", "trace"], timeout=120)
        ctx.out.close()
        try:
            clean_scratch(ctx.scratch)
        except Exception as e:
            log("scratch cleanup skipped: %r" % e)

    log("done. Results in %s" % ctx.run_dir)
    log("copy that folder back to the host, then run analyze_overhead.py on it")


if __name__ == "__main__":
    main()
