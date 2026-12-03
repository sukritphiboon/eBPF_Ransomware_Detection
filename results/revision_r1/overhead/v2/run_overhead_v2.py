#!/usr/bin/env python3
"""
run_overhead_v2.py - overhead campaign v2 (revision R1, reviewer point 6).

Reuses run_overhead.py (same folder or parent folder) for conditions, measurement,
records and safety guards, and adds:
  * condition "kernel": sensor_only.py with OVH_NO_SUBMIT=1 (probes run, nothing is
    submitted to the ring buffer) -> in-kernel probe cost only;
  * micro workloads: per-call cost of 4 KB pwrite / pread on a page-cache file (wloop);
  * macro workloads: git 2.43.0 compile (make -j4), rsync of /usr/lib (cold cache),
    PostgreSQL pgbench (only if a server is reachable on the given socket);
  * sweep with 3 repeats per rate.
Conditions: off, kernel, sensor, full (rotated order per repeat).
Does not execute or read any malware sample.
"""
import argparse, datetime, json, os, random, re, shutil, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if os.path.exists(os.path.join(p, "run_overhead.py")):
        sys.path.insert(0, p)
        break
import run_overhead as R

R.CONDS = ["off", "kernel", "sensor", "full"]
R.HERE = os.path.dirname(os.path.abspath(R.__file__))      # sensor_only.py lives next to run_overhead.py

PARAMS = {
    "full": dict(reps=10, micro_n=1000000, micro_region_mb=64,
                 sweep_rates=[1000, 2000, 5000, 10000, 20000, 40000, 80000],
                 sweep_runtime=30, sweep_reps=3, pg_T=60, pg_clients=8, pg_threads=4,
                 settle_s=5, gap_s=5, quiet_wait_max_s=1500, quiet_need_s=120, drain_max_s=30),
    "smoke": dict(reps=1, micro_n=100000, micro_region_mb=16,
                  sweep_rates=[2000, 40000], sweep_runtime=5, sweep_reps=1,
                  pg_T=10, pg_clients=8, pg_threads=4,
                  settle_s=3, gap_s=2, quiet_wait_max_s=900, quiet_need_s=60, drain_max_s=15),
}

GIT_TGZ = "/root/overhead/v2src/git-2.43.0.tar.gz"
GIT_SHA256 = "ed238f5c72a014f238cc49fe7df4c6883732a3881111b381c105e2c5be77302f"
MAKE_FLAGS = ["NO_CURL=1", "NO_OPENSSL=1", "NO_GETTEXT=1", "NO_TCLTK=1", "NO_EXPAT=1",
              "NO_PERL=1", "NO_PYTHON=1"]
PG_BIN = "/usr/lib/postgresql/16/bin"
PG_SOCK, PG_PORT, PG_DB = "/srv/overhead_pg/sock", "55432", "bench"


class Cond2(R.Cond):
    def start(self):
        if self.name == "kernel":
            os.environ["OVH_NO_SUBMIT"] = "1"
            self.name = "sensor"
            try:
                info = super().start()
                log_txt = R.read_text(self.logf.name) if self.logf else ""
                if "NO-SUBMIT mode" not in log_txt:
                    raise RuntimeError("kernel condition: sensor_only.py did not confirm NO-SUBMIT mode")
            finally:
                self.name = "kernel"
                os.environ.pop("OVH_NO_SUBMIT", None)
            return info
        return super().start()

    def drain(self, max_s=180):
        return super().drain(max_s=self.ctx.p["drain_max_s"])


R.Cond = Cond2


# ------------------------------------------------------------------ workloads
def wl_micro(mode):
    def wl(ctx):
        path = os.path.join(ctx.scratch, "wloop.bin")
        rc, out, err = R.run_cmd([ctx.wloop, mode, str(ctx.p["micro_n"]),
                                  str(ctx.p["micro_region_mb"]), path], timeout=900)
        res = {"micro_rc": rc}
        if rc == 0:
            try:
                res.update({"micro_" + k: v for k, v in json.loads(out.strip().splitlines()[-1]).items()})
            except Exception as e:
                res["micro_parse_error"] = repr(e)
        else:
            res["micro_stderr"] = err[-300:]
        return res
    return wl


def wl_compile(ctx):
    d = os.path.join(ctx.scratch, "gitbuild")
    os.makedirs(d, exist_ok=True)
    rc0, _o, e0 = R.run_cmd(["tar", "xzf", GIT_TGZ, "-C", d], timeout=600)   # untimed
    if rc0 != 0:
        return {"compile_rc": rc0, "compile_stderr": e0[-300:]}
    src = os.path.join(d, "git-2.43.0")
    R.run_cmd(["sync"], timeout=300)
    t = time.monotonic()
    p = subprocess.run(["make", "-j4"] + MAKE_FLAGS, cwd=src, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, timeout=1800)
    wall = time.monotonic() - t
    return {"compile_rc": p.returncode, "cmd_wall_s": round(wall, 3),
            "compile_stderr": (p.stderr or "")[-300:] if p.returncode else ""}


def wl_rsync_big(ctx):
    dst = os.path.join(ctx.scratch, "rsync_big")
    t = time.monotonic()
    rc, _o, e = R.run_cmd(["rsync", "-a", "/usr/lib/", dst + "/"], timeout=1800)
    wall = time.monotonic() - t
    return {"rsync_rc": rc, "cmd_wall_s": round(wall, 3), "rsync_stderr": e[-300:] if rc else ""}


def _pg(args, timeout):
    cmd = ["su", "postgres", "-c", " ".join(args)]
    return R.run_cmd(cmd, timeout=timeout)


def pg_available():
    if not os.path.exists(os.path.join(PG_BIN, "pgbench")):
        return False
    rc, out, _e = _pg([PG_BIN + "/psql", "-h", PG_SOCK, "-p", PG_PORT, "-d", PG_DB, "-tAc",
                       "'select count(*) from pgbench_accounts'"], 60)
    return rc == 0 and out.strip().isdigit()


def wl_pgbench(ctx):
    _pg([PG_BIN + "/psql", "-h", PG_SOCK, "-p", PG_PORT, "-d", PG_DB, "-c",
         "'TRUNCATE pgbench_history; CHECKPOINT;'"], 300)                      # untimed
    T = ctx.p["pg_T"]
    rc, out, err = _pg([PG_BIN + "/pgbench", "-h", PG_SOCK, "-p", PG_PORT, "-n",
                        "-c", str(ctx.p["pg_clients"]), "-j", str(ctx.p["pg_threads"]),
                        "-T", str(T), PG_DB], T + 300)
    res = {"pg_rc": rc}
    txt = out + "\n" + err
    m = re.search(r"tps = ([0-9.]+) \(without initial connection time\)", txt)
    if m:
        res["pg_tps"] = float(m.group(1))
    m = re.search(r"latency average = ([0-9.]+) ms", txt)
    if m:
        res["pg_lat_ms"] = float(m.group(1))
    m = re.search(r"number of transactions actually processed: (\d+)", txt)
    if m:
        res["pg_tx"] = int(m.group(1))
    if rc != 0:
        res["pg_stderr"] = err[-300:]
    return res


def log(msg):
    R.log(msg)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="overhead campaign v2 (benign host only)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--py", required=True, help="python with bcc/torch for the service")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--phases", default="main,sweep")
    ap.add_argument("--workloads", default="micro_write,micro_read,compile,rsync_big,pgbench")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--allow-no-bpftool", action="store_true")
    ap.add_argument("--allow-noisy", action="store_true")
    ap.add_argument("--sim-script", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    random.seed(42)
    ctx = R.Ctx()
    ctx.mode = "smoke" if args.smoke else "full"
    ctx.p = dict(PARAMS[ctx.mode])
    if args.reps:
        ctx.p["reps"] = args.reps
    ctx.trace_dir, ctx.py = args.trace_dir, args.py
    ctx.scratch = os.path.abspath(args.scratch)
    ctx.sim_script, ctx.sim_py = None, "python3"
    ctx.cfg_path = args.config
    ctx.cfg_text = R.read_text(ctx.cfg_path)
    ctx.ringbuf_mb = R.yaml_ringbuf_mb(ctx.cfg_text)
    ctx.port = R.yaml_web_port(ctx.cfg_text)
    ctx.have_bpftool = shutil.which("bpftool") is not None
    ctx.wloop = os.path.join(HERE, "wloop")
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]

    WL = {"micro_write": wl_micro("write"), "micro_read": wl_micro("read"),
          "compile": wl_compile, "rsync_big": wl_rsync_big, "pgbench": wl_pgbench}
    for w in workloads:
        if w not in WL:
            sys.exit("unknown workload " + w)

    checks = R.preflight(ctx, args)
    extra = [("wloop binary built", os.access(ctx.wloop, os.X_OK), "gcc -O2 -o wloop wloop.c"),
             ("git tarball present", os.path.exists(GIT_TGZ), GIT_TGZ)]
    if os.path.exists(GIT_TGZ):
        extra.append(("git tarball sha256", R.file_sha256(GIT_TGZ) == GIT_SHA256, "hash mismatch"))
    if "pgbench" in workloads:
        ok = pg_available()
        extra.append(("pgbench server reachable (else workload dropped)", ok, "see README"))
        if not ok:
            workloads.remove("pgbench")
    print("\nPreflight")
    bad = False
    for name, ok, msg, crit in checks + [(a, b, c, a != "pgbench server reachable (else workload dropped)") for a, b, c in extra]:
        print("  [%s] %s %s" % ("ok " if ok else ("FAIL" if crit else "warn"), name, "" if ok else "- " + msg))
        bad = bad or (not ok and crit)
    if bad:
        sys.exit("Preflight failed; nothing started.")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_smoke" if args.smoke else "")
    ctx.run_dir = os.path.abspath(args.out or os.path.join(HERE, "runs", stamp))
    print("\nPlan: mode=%s phases=%s workloads=%s reps=%d conds=%s\n      results=%s"
          % (ctx.mode, phases, workloads, ctx.p["reps"], R.CONDS, ctx.run_dir))
    if not args.yes and input("Type 'yes' to start: ").strip().lower() != "yes":
        sys.exit("cancelled")

    os.makedirs(ctx.run_dir, exist_ok=True)
    ctx.out = open(os.path.join(ctx.run_dir, "records.jsonl"), "w", encoding="utf-8")
    env = R.capture_env(ctx, args)
    env.update({"campaign": "v2", "workloads": workloads, "conds": R.CONDS,
                "git_tgz_sha256": GIT_SHA256, "make_flags": MAKE_FLAGS})
    with open(os.path.join(ctx.run_dir, "env.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=1, default=str)
    ctx.overhead_yaml = os.path.join(ctx.run_dir, "trace_overhead.yaml")
    with open(ctx.overhead_yaml, "w", encoding="utf-8") as f:
        f.write(R.make_overhead_yaml(ctx.cfg_text,
                                     log_file=os.path.join(ctx.run_dir, "service_logs", "alerts.jsonl")))

    def _term(s, f):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    try:
        others = R.other_sensor_processes()
        if others:
            raise RuntimeError("another sensor process is running: %s" % "; ".join(others)[:300])
        R.clean_scratch(ctx.scratch)
        if args.allow_noisy:
            q = {"ok": None, "skipped": True, "loadavg1": R.loadavg1()}
        else:
            log("waiting for quiet")
            q = R.wait_for_quiet(ctx.p["quiet_wait_max_s"], ctx.p["quiet_need_s"])
        ctx.out.write(json.dumps({"phase": "quiet_gate", "t": R.now_iso(), **q}) + "\n")
        ctx.out.flush()
        log("quiet gate: %s" % json.dumps(q))
        if q.get("ok") is False:
            raise RuntimeError("host never became quiet")

        if "main" in phases:
            for rep in range(ctx.p["reps"]):
                order = R.rotate_order(rep)
                log("=== main, repeat %d/%d, order %s ===" % (rep + 1, ctx.p["reps"], order))
                for cname in order:
                    def body(cond, rep=rep):
                        for w in workloads:
                            R.run_one(ctx, cond, "main", rep, w, WL[w])
                            time.sleep(ctx.p["gap_s"])
                    R.safe_block(ctx, cname, "main%d" % rep, body)
        if "sweep" in phases:
            for rep in range(ctx.p["sweep_reps"]):
                order = R.rotate_order(rep)
                log("=== sweep, repeat %d/%d, order %s ===" % (rep + 1, ctx.p["sweep_reps"], order))
                for cname in order:
                    def body(cond, rep=rep):
                        for rate in ctx.p["sweep_rates"]:
                            R.run_one(ctx, cond, "sweep", rep, "sweep", R.make_sweep(rate),
                                      params_extra={"target_iops": rate})
                            time.sleep(ctx.p["gap_s"])
                    R.safe_block(ctx, cname, "sweep%d" % rep, body)
    except KeyboardInterrupt:
        log("interrupted; partial results kept")
    except R.DiskGuard as e:
        log("ABORT (disk guard): %s" % e)
    finally:
        ctx.out.close()
        try:
            R.clean_scratch(ctx.scratch)
        except Exception as e:
            log("scratch cleanup skipped: %r" % e)
    log("done. Results in %s" % ctx.run_dir)


if __name__ == "__main__":
    main()
