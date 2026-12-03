#!/usr/bin/env python3
"""
selftest_offline.py - checks run_overhead.py / sensor_only.py / analyze_overhead.py
WITHOUT eBPF, using fake fio / bpftool / systemctl / bcc / dashboard programs.

It proves the control flow, record format, parsers, yaml rewrite and analyzer work.
It does NOT prove that eBPF, BCC, bpftool or the real service behave on the VM: the first
run on the VM must be --smoke.

Usage:  python3 selftest_offline.py
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_overhead as ro            # noqa: E402
import analyze_overhead as ao        # noqa: E402

FAILS = []


def check(name, cond, extra=""):
    print("  [%s] %s %s" % ("ok " if cond else "FAIL", name, extra))
    if not cond:
        FAILS.append(name)


SAMPLE_YAML = """model:
  checkpoint: models/best_clear_ulstm.pth
  threshold: 0.85
sensor:
  disk_prefix: all
  ringbuf_size_mb: 32            # shared ring buffer
alert:
  action: quarantine      # log | kill | quarantine
  log_file: /var/log/trace/alerts.jsonl
  snapshot_enabled: true
web:
  host: 0.0.0.0
  port: 18842
"""

FIO_JSON = {
    "fio version": "fio-3.36",
    "jobs": [{"jobname": "x", "job_runtime": 1000,
              "read": {"io_bytes": 4096000, "bw": 4000, "iops": 1000.0,
                       "clat_ns": {"mean": 20000.0, "percentile": {"99.000000": 80000, "99.900000": 120000}}},
              "write": {"io_bytes": 4096000, "bw": 4000, "iops": 1000.0,
                        "clat_ns": {"mean": 30000.0, "percentile": {"99.000000": 90000, "99.900000": 150000}}}}]}


def unit_tests():
    print("unit tests")
    # percpu dump, formatted (BTF) and raw byte forms
    fmt_dump = [{"key": 0, "values": [{"cpu": 0, "value": 3}, {"cpu": 1, "value": 4}]}]
    raw_dump = [{"key": ["0x00", "0x00", "0x00", "0x00"],
                 "values": [{"cpu": 0, "value": ["0x05", "0x00", "0x00", "0x00", "0x00", "0x00", "0x00", "0x00"]},
                            {"cpu": 1, "value": ["0x02", "0x01", "0x00", "0x00", "0x00", "0x00", "0x00", "0x00"]}]}]
    wrapped = [{"formatted": {"key": 0, "values": [{"cpu": 0, "value": 10}]}}]
    check("sum_percpu_dump formatted", ro.sum_percpu_dump(fmt_dump) == 7)
    check("sum_percpu_dump raw bytes", ro.sum_percpu_dump(raw_dump) == 5 + 258)
    check("sum_percpu_dump formatted wrapper", ro.sum_percpu_dump(wrapped) == 10)
    # fio parse with a warning line before the JSON
    r = ro.parse_fio("fio: warning line\n" + json.dumps(FIO_JSON))
    check("parse_fio iops/p99", r["write_iops"] == 1000.0 and r["write_clat_p99_us"] == 90.0
          and r["read_clat_p99_us"] == 80.0, str(r))
    # yaml rewrite changes exactly one line
    new = ro.make_overhead_yaml(SAMPLE_YAML)
    a, b = SAMPLE_YAML.splitlines(), new.splitlines()
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    check("yaml rewrite: action -> log and snapshot_enabled -> false (2 lines)", len(diff) == 2
          and any("action: log" in y for _x, y in diff) and any("snapshot_enabled: false" in y for _x, y in diff), str(diff))
    new2 = ro.make_overhead_yaml(SAMPLE_YAML, log_file="/tmp/x/alerts.jsonl")
    diff2 = [(x, y) for x, y in zip(a, new2.splitlines()) if x != y]
    check("yaml rewrite with log_file: exactly three lines", len(diff2) == 3
          and any("log_file: /tmp/x/alerts.jsonl" in y for _x, y in diff2), str(diff2))
    no_snap = SAMPLE_YAML.replace("  snapshot_enabled: true\n", "")
    new3 = ro.make_overhead_yaml(no_snap)
    check("yaml rewrite inserts snapshot_enabled: false when the key is missing",
          "snapshot_enabled: false" in new3 and "action: log" in new3, new3[:400])
    check("yaml ringbuf/port parse", ro.yaml_ringbuf_mb(SAMPLE_YAML) == 32 and ro.yaml_web_port(SAMPLE_YAML) == 18842)
    # rotation covers every condition in the first position
    firsts = {ro.rotate_order(i)[0] for i in range(3)}
    check("rotate_order first position cycles", firsts == set(ro.CONDS))
    # cpu delta
    a = dict(user=100, nice=0, system=100, idle=700, iowait=100, irq=0, softirq=0, steal=0)
    b = dict(user=200, nice=0, system=200, idle=1300, iowait=100, irq=0, softirq=0, steal=0)
    d = ro.cpu_delta_pct(a, b)
    check("cpu_delta_pct busy 25%", abs(d["busy_pct"] - 25.0) < 1e-9, str(d))
    # compute_record: sensor and full
    pre = {"cpu": a, "proc": (1.0, 1.0), "mem": {"rss_kb": 100, "hwm_kb": 110},
           "counters": {"io_events": 100, "net_events": 0, "drops_self": 0}, "drops_bpftool": 5}
    post = {"cpu": b, "proc": (2.0, 1.5), "mem": {"rss_kb": 120, "hwm_kb": 130},
            "counters": {"io_events": 1100, "net_events": 2, "drops_self": 10}, "drops_bpftool": 105}
    rec = ro.compute_record(pre, post, 10.0, "sensor")
    check("compute_record sensor proc_cpu 15%", abs(rec["proc_cpu_pct"] - 15.0) < 1e-6, str(rec.get("proc_cpu_pct")))
    check("compute_record sensor loss", rec["drops_used"] == 100 and abs(rec["loss_pct"] - 100.0 * 100 / 1100) < 1e-3,
          str(rec))
    pre2 = {"cpu": a, "proc": (0.0, 0.0), "mem": {"rss_kb": 1, "hwm_kb": 1},
            "counters": {"hooked": 10, "events": 10, "lost_api": 0, "alert_count": 3}, "drops_bpftool": None}
    post2 = {"cpu": b, "proc": (1.0, 1.0), "mem": {"rss_kb": 2, "hwm_kb": 2},
             "counters": {"hooked": 1010, "events": 900, "lost_api": 20, "alert_count": 3}, "drops_bpftool": None}
    rec2 = ro.compute_record(pre2, post2, 10.0, "full")
    check("compute_record full falls back to api drops", rec2["drops_used"] == 20 and rec2["alerts_delta"] == 0,
          str(rec2))
    # welch
    w = ao.welch_diff([10, 10.2, 9.8, 10.1], [11, 11.2, 10.8, 11.1])
    check("welch_diff sign and CI around +1", w and 0.8 < w[0] < 1.2 and w[1] > 0, str(w))
    # progs delta
    pre_p = {1: {"name": "trace_read", "run_cnt": 10, "run_time_ns": 1000}}
    post_p = {1: {"name": "trace_read", "run_cnt": 110, "run_time_ns": 21000}}
    check("prog_stats_delta ns/call", ro.prog_stats_delta(pre_p, post_p)["trace_read"]["ns_per_call"] == 200.0)

    # scratch safety
    d = tempfile.mkdtemp(prefix="scr_")
    open(os.path.join(d, "precious.txt"), "w").write("x")
    try:
        ro.ensure_scratch(d)
        ok_refuse = False
    except RuntimeError:
        ok_refuse = True
    check("ensure_scratch refuses a non-empty dir without sentinel", ok_refuse)
    try:
        ro.clean_scratch(d)
        ok_refuse2 = False
    except RuntimeError:
        ok_refuse2 = True
    check("clean_scratch refuses without sentinel; file kept", ok_refuse2 and os.path.exists(os.path.join(d, "precious.txt")))
    d2 = os.path.join(tempfile.mkdtemp(prefix="scr2_"), "new")
    ro.ensure_scratch(d2)
    open(os.path.join(d2, "junk"), "w").write("x")
    ro.clean_scratch(d2)
    check("clean_scratch empties but keeps the sentinel", os.listdir(d2) == [ro.SENTINEL])

    # service log counting
    class _F: pass
    c = ro.Cond("full", type("C", (), {"run_dir": d2})(), "t")
    c.logf = _F()
    c.logf.name = os.path.join(d2, "svc.log")
    with open(c.logf.name, "w") as f:
        f.write("old line ALERT PID=1\n")
    off = c.log_offset()
    with open(c.logf.name, "a") as f:
        f.write("x ALERT PID=5 comm=a\nx SUPPRESSED PID=6 comm=b\nx SUPPRESSED PID=7 comm=c\n")
    check("log_counts_since counts only new lines", c.log_counts_since(off) == (1, 2), str(c.log_counts_since(off)))

    # block failure policy
    class _Out:
        def __init__(self): self.lines = []
        def write(self, t): self.lines.append(t)
        def flush(self): pass
    fake_ctx = type("X", (), {})()
    fake_ctx.out = _Out()
    real_with_block = ro.with_block
    def boom(ctx, cname, tag, fn): raise RuntimeError("boom")
    ro.with_block = boom
    ro.FAIL_COUNT.clear()
    try:
        ro.safe_block(fake_ctx, "full", "t1", None)
        first_ok = True
    except Exception:
        first_ok = False
    try:
        ro.safe_block(fake_ctx, "full", "t2", None)
        second_raises = False
    except RuntimeError:
        second_raises = True
    ro.with_block = real_with_block
    ro.FAIL_COUNT.clear()
    check("safe_block: first failure is recorded and survived, second consecutive aborts",
          first_ok and second_raises and len(fake_ctx.out.lines) >= 1)

    # disk guard (the first smoke run on the VM filled / and silently invalidated the results)
    real_free = ro.free_mb
    gctx = type("G", (), {"scratch": "/nonexistent"})()
    ro.free_mb = lambda p: 100 if p == "/" else 5000
    try:
        ro.disk_guard(gctx); g1 = False
    except ro.DiskGuard:
        g1 = True
    ro.free_mb = lambda p: 5000 if p == "/" else 500
    try:
        ro.disk_guard(gctx); g2 = False
    except ro.DiskGuard:
        g2 = True
    ro.free_mb = lambda p: 5000
    g3 = ro.disk_guard(gctx) == (5000, 5000)
    ro.free_mb = real_free
    check("disk_guard raises for low root / low scratch, passes otherwise", g1 and g2 and g3, str((g1, g2, g3)))

    ro.with_block = lambda ctx, cname, tag, fn: (_ for _ in ()).throw(ro.DiskGuard("full"))
    ro.FAIL_COUNT.clear()
    try:
        ro.safe_block(fake_ctx, "full", "tg", None); swallowed = True
    except ro.DiskGuard:
        swallowed = False
    ro.with_block = real_with_block
    ro.FAIL_COUNT.clear()
    check("safe_block does not swallow DiskGuard", not swallowed)

    # quiet gate (fake clock, so the test is instant)
    class _FakeTime:
        def __init__(self): self.t = 0.0
        def monotonic(self): return self.t
        def sleep(self, s): self.t += s
    real_time, real_load = ro.time, ro.loadavg1
    ft = _FakeTime()
    ro.time = ft
    loads = [1.0, 1.0, 1.0] + [0.2] * 1000
    it = iter(loads)
    ro.loadavg1 = lambda: next(it)
    q_ok = ro.wait_for_quiet(max_wait_s=300, need_s=20)
    ro.loadavg1 = lambda: 1.0
    q_bad = ro.wait_for_quiet(max_wait_s=60, need_s=20)
    ro.time, ro.loadavg1 = real_time, real_load
    check("wait_for_quiet returns ok after a busy start, once load stays low", q_ok["ok"] and q_ok["waited_s"] >= 35,
          str(q_ok))
    check("wait_for_quiet gives up with ok=False when the load never drops", q_bad["ok"] is False
          and "top_cpu" in q_bad, str(q_bad)[:200])

    # duration estimate must include model start-up and drain (the first estimate was 3x too low)
    ectx = type("E", (), {})()
    ectx.p = dict(ro.PARAMS["smoke"])
    est_smoke = ro.estimate_minutes(ectx, ["main", "sweep", "bpfstats"], ["idle", "fio_seq", "fio_randrw", "tar", "rsync"])
    ectx.p = dict(ro.PARAMS["full"])
    est_full = ro.estimate_minutes(ectx, ["main", "sweep", "bpfstats"], ["idle", "fio_seq", "fio_randrw", "tar", "rsync"])
    check("estimate_minutes(smoke) is near the measured 13.5 min on a quiet VM", 9.0 <= est_smoke <= 20.0, "%.1f" % est_smoke)
    check("estimate_minutes(full) is between 1.2 and 3 hours", 72.0 <= est_full <= 180.0, "%.1f" % est_full)

    # analyzer helpers
    check("run_ok rejects failed fio / accepts clean run", not ao.run_ok({"fio_rc": 1}) and ao.run_ok({"fio_rc": 0})
          and not ao.run_ok({"tar_rcs": [2]}) and ao.run_ok({"tar_rcs": [0, 1]}))
    check("sum_or_dash shows '-' for no data, not 0", ao.sum_or_dash([]) == "-" and ao.sum_or_dash([1.0, 2.0]) == "3")


FAKE_FIO = r'''#!/usr/bin/env python3
import json, os, sys, time
a = sys.argv[1:]
def opt(k, d=None):
    for x in a:
        if x.startswith("--%s=" % k):
            return x.split("=", 1)[1]
    return d
rt = float(opt("runtime", "0.3")) if "--time_based" in a else 0.3
iops = float(opt("rate_iops", "20000"))
time.sleep(rt)
ev = os.environ.get("FAKE_EVENTS")
if ev:
    with open(ev, "a") as f:
        f.write("%d\n" % int(iops * max(rt, 0.3)))
w = {"io_bytes": 1000, "bw": 4000, "iops": iops, "clat_ns": {"mean": 30000.0, "percentile": {"99.000000": 90000, "99.900000": 150000}}}
r = {"io_bytes": 1000, "bw": 4000, "iops": 1000.0, "clat_ns": {"mean": 20000.0, "percentile": {"99.000000": 80000, "99.900000": 120000}}}
j = {"jobname": "x", "job_runtime": int(rt * 1000), "write": w}
if opt("rw") == "randrw":
    j["read"] = r
print("fio: fake warning line")
print(json.dumps({"fio version": "fake", "jobs": [j]}))
'''

FAKE_SYSTEMCTL = "#!/bin/sh\nif [ \"$1\" = \"is-active\" ]; then echo inactive; exit 3; fi\nexit 0\n"
FAKE_RSYNC = "#!/bin/sh\nsleep 0.2\nexit 0\n"

FAKE_BPFTOOL = r'''#!/usr/bin/env python3
import json, os, sys
a = [x for x in sys.argv[1:] if x != "-j"]
cnt_file = os.environ["FAKE_PROGCNT"]
if a[:2] == ["map", "show"]:
    print(json.dumps([{"id": 7, "name": "drop_count", "type": "percpu_array", "max_entries": 1, "bytes_memlock": 4096},
                      {"id": 8, "name": "events", "type": "ringbuf", "max_entries": 33554432, "bytes_memlock": 33558528}]))
elif a[:2] == ["map", "dump"]:
    print(json.dumps([{"key": 0, "values": [{"cpu": 0, "value": 0}, {"cpu": 1, "value": 0}]}]))
elif a[:2] == ["prog", "show"]:
    try:
        n = int(open(cnt_file).read())
    except Exception:
        n = 0
    n += 1000
    open(cnt_file, "w").write(str(n))
    print(json.dumps([{"id": 21, "name": "trace_read", "run_cnt": n, "run_time_ns": n * 300},
                      {"id": 22, "name": "trace_write", "run_cnt": n, "run_time_ns": n * 400}]))
else:
    print("{}")
'''

FAKE_PY = r'''#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
exec python3 "$@"
'''

FAKE_BCC = r'''
import os, time
class _Map:
    def __init__(self, vals=None):
        self._v = vals or {}
    def values(self):
        return [[0, 0]]
    def open_ring_buffer(self, cb):
        self.cb = cb
class BPF:
    def __init__(self, text=None):
        self._maps = {"events": _Map(), "net_events": _Map(), "drop_count": _Map()}
        self._seen = 0
    def attach_kprobe(self, **kw): pass
    def attach_kretprobe(self, **kw): pass
    def __getitem__(self, k): return self._maps[k]
    def ring_buffer_poll(self, timeout=100):
        time.sleep(timeout / 1000.0)
        p = os.environ.get("FAKE_EVENTS")
        total = 0
        if p and os.path.exists(p):
            total = sum(int(x) for x in open(p).read().split() if x.strip())
        n = min(total - self._seen, 5000)
        for _ in range(max(n, 0)):
            self._maps["events"].cb(None, None, 0)
        self._seen += max(n, 0)
'''

FAKE_BPF_PROGRAM = "BPF_SOURCE = 'SENSOR_PID __RINGBUF_SIZE__'\n"

FAKE_DASH = r'''#!/usr/bin/env python3
import json, os, re, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
cfg = open(sys.argv[sys.argv.index("--config") + 1]).read()
port = int(re.search(r"(?m)^\s*port:\s*(\d+)", cfg).group(1))
assert re.search(r"(?m)^\s*action:\s*log\b", cfg), "overhead yaml must use action: log"
def total():
    p = os.environ.get("FAKE_EVENTS")
    if p and os.path.exists(p):
        return sum(int(x) for x in open(p).read().split() if x.strip())
    return 0
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        t = total()
        body = json.dumps({"total_hooked": t, "total_events": int(t * 0.99), "lost_events": 0, "alert_count": 0}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
srv = HTTPServer(("127.0.0.1", port), H)
def stop(*a):
    threading.Thread(target=srv.shutdown, daemon=True).start()
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
time.sleep(2.0)   # like the real service: web server is up BEFORE the probes are attached
print("TRACE monitoring active", file=sys.stderr, flush=True)
th.join()
'''


def write_exec(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def integration_test():
    print("integration test with fakes (about 2-3 minutes)")
    tmp = tempfile.mkdtemp(prefix="overhead_selftest_")
    bindir = os.path.join(tmp, "bin")
    pylib = os.path.join(tmp, "pylib")
    trace_dir = os.path.join(tmp, "opt_trace")
    for d in (bindir, pylib, trace_dir):
        os.makedirs(d)
    write_exec(os.path.join(bindir, "fio"), FAKE_FIO)
    write_exec(os.path.join(bindir, "systemctl"), FAKE_SYSTEMCTL)
    write_exec(os.path.join(bindir, "rsync"), FAKE_RSYNC)
    write_exec(os.path.join(bindir, "bpftool"), FAKE_BPFTOOL)
    write_exec(os.path.join(bindir, "fakepy"), FAKE_PY)
    with open(os.path.join(pylib, "bcc.py"), "w", encoding="utf-8") as f:
        f.write(FAKE_BCC)
    with open(os.path.join(trace_dir, "bpf_program.py"), "w", encoding="utf-8") as f:
        f.write(FAKE_BPF_PROGRAM)
    write_exec(os.path.join(trace_dir, "trace_dashboard.py"), FAKE_DASH)
    cfg = os.path.join(tmp, "trace.yaml")
    with open(cfg, "w", encoding="utf-8") as f:
        f.write(SAMPLE_YAML)
    scratch = os.path.join(tmp, "scratch")
    out = os.path.join(tmp, "run")

    os.environ["PATH"] = bindir + os.pathsep + os.environ["PATH"]
    os.environ["PYTHONPATH"] = pylib
    os.environ["FAKE_EVENTS"] = os.path.join(tmp, "events.txt")
    os.environ["FAKE_PROGCNT"] = os.path.join(tmp, "progcnt.txt")
    ro.os.geteuid = lambda: 0
    # tiny parameters so the test is quick
    ro.PARAMS["smoke"].update(dict(idle_s=1, randrw_runtime=1, sweep_runtime=1, stats_runtime=1,
                                   settle_s=1, gap_s=0, sweep_rates=[2000, 20000]))
    argv = ["--smoke", "--yes", "--allow-noisy", "--trace-dir", trace_dir, "--config", cfg,
            "--py", os.path.join(bindir, "fakepy"), "--scratch", scratch, "--out", out]
    t0 = time.time()
    ro.main(argv)
    print("  runner finished in %.0fs" % (time.time() - t0))

    rf = os.path.join(out, "records.jsonl")
    check("records.jsonl written", os.path.exists(rf))
    check("env.json written", os.path.exists(os.path.join(out, "env.json")))
    recs, blocks, env = ao.load([out])
    phases = {}
    for r in recs:
        phases.setdefault(r["phase"], []).append(r)
    check("main records = 5 workloads x 3 conds", len(phases.get("main", [])) == 15, str(len(phases.get("main", []))))
    check("sweep records = 2 rates x 3 conds", len(phases.get("sweep", [])) == 6, str(len(phases.get("sweep", []))))
    check("bpfstats records = 2", len(phases.get("bpfstats", [])) == 2, str(len(phases.get("bpfstats", []))))
    check("blocks recorded", len(blocks) >= 8, str(len(blocks)))
    sens = [r for r in phases["main"] if r["cond"] == "sensor" and r["workload"] == "fio_randrw"]
    full = [r for r in phases["main"] if r["cond"] == "full" and r["workload"] == "fio_randrw"]
    check("sensor record has proc_cpu_pct and io_events", sens and sens[0].get("proc_cpu_pct") is not None
          and sens[0].get("io_events") is not None, str(sens[0] if sens else None)[:300])
    check("full record has hooked and drain_s", full and full[0].get("hooked") is not None
          and full[0].get("drain_s") is not None, str(full[0] if full else None)[:300])
    check("bpf drops read via bpftool (fake)", sens and sens[0].get("drops_bpftool") == 0)
    check("prog stats captured", any("prog_stats" in r and r["prog_stats"] for r in phases["bpfstats"]))
    ov = open(os.path.join(out, "trace_overhead.yaml"), encoding="utf-8").read()
    import re as _re
    check("overhead yaml uses action log", bool(_re.search(r"(?m)^\s*action:\s*log\b", ov))
          and not _re.search(r"(?m)^\s*action:\s*quarantine", ov))
    check("scratch left empty (sentinel only)", os.listdir(scratch) == [ro.SENTINEL])
    check("main records carry window_s, rss_peak_sampled_kb", all(
        r.get("window_s") is not None for r in phases["main"]) and any(
        r.get("rss_peak_sampled_kb") for r in phases["main"] if r["cond"] != "off"))
    check("full records carry unprocessed_pct and cpu_s_per_kev", all(
        r.get("unprocessed_pct") is not None and r.get("cpu_s_per_kev") is not None
        for r in phases["main"] if r["cond"] == "full" and r["workload"] in ("fio_seq", "fio_randrw")),
        str([ (r.get("unprocessed_pct"), r.get("cpu_s_per_kev")) for r in phases["main"] if r["cond"] == "full"][:4]))
    check("quiet gate recorded as skipped (--allow-noisy)", len(ao.GATES) == 1 and ao.GATES[0].get("skipped"),
          str(ao.GATES))
    check("run records carry root_free_mb and scratch_free_mb", all(
        r.get("root_free_mb") is not None and r.get("scratch_free_mb") is not None for r in phases["main"]))
    check("unprocessed_pct is never negative", all((r.get("unprocessed_pct") or 0) >= 0 for r in phases["main"]))
    check("env.json records background state", bool(env) and "background" in env
          and "root_free_mb" in env["background"], str((env or {}).get("background"))[:200])
    check("drops_src recorded", any(r.get("drops_src") == "bpftool" for r in phases["main"] if r["cond"] != "off"))
    check("tar/rsync records carry cmd_wall_s", all(r.get("cmd_wall_s") is not None for r in phases["main"]
                                                      if r["workload"] in ("tar", "rsync")))
    rss_sensor = [r for r in phases["main"] if r["cond"] == "sensor" and r["workload"] == "idle"]
    check("sensor fresh counters via SIGUSR1 (io_events not None)", rss_sensor and rss_sensor[0].get("io_events") is not None)

    ao.main([out])
    html_p = os.path.join(out, "overhead_summary.html")
    tj = os.path.join(out, "overhead_tables.json")
    check("analyzer wrote html and json", os.path.exists(html_p) and os.path.exists(tj))
    T = json.load(open(tj, encoding="utf-8"))
    check("analyzer slowdown rows exist", len(T["slowdown"]) > 0)
    check("analyzer sweep rows = 2", len(T["sweep"]) == 2)
    check("analyzer prog rows exist", len(T["progs"]) > 0)

    # a disk-full stop in the middle of a campaign must end cleanly and keep the earlier records
    out2 = os.path.join(tmp, "run2")
    real_dg = ro.disk_guard
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise ro.DiskGuard("test: pretend / is full")
        return real_dg(ctx)
    ro.disk_guard = flaky
    try:
        ro.main(["--smoke", "--yes", "--allow-noisy", "--phases", "main", "--workloads", "idle",
                 "--trace-dir", trace_dir, "--config", cfg, "--py", os.path.join(bindir, "fakepy"),
                 "--scratch", scratch, "--out", out2])
        aborted_cleanly = True
    except BaseException as e:      # noqa: BLE001 - the point is that nothing escapes
        aborted_cleanly = False
        print("  unexpected exception:", repr(e))
    finally:
        ro.disk_guard = real_dg
    n_main2 = sum(1 for ln in open(os.path.join(out2, "records.jsonl"), encoding="utf-8")
                  if '"phase": "main"' in ln)
    check("DiskGuard mid-campaign: main() returns cleanly and keeps the 2 records already written",
          aborted_cleanly and n_main2 == 2, "clean=%s main_records=%d" % (aborted_cleanly, n_main2))


def main():
    unit_tests()
    integration_test()
    print()
    if FAILS:
        print("FAILED: %s" % FAILS)
        sys.exit(1)
    print("ALL OFFLINE CHECKS PASSED (fakes only; run --smoke on the VM next)")


if __name__ == "__main__":
    main()
