#!/usr/bin/env python3
"""analyze_v2.py - tables for overhead campaign v2. Standard library only.
Every number is computed from records.jsonl.  Two CIs are given for relative overhead:
  (a) Welch 95% CI of the difference of means, divided by the 'off' mean (as in v1);
  (b) percentile bootstrap 95% CI of the ratio of means (10,000 resamples, seed 42).
Usage: python analyze_v2.py runs/<folder> [--out dir]
"""
import argparse, json, os, random, statistics, sys, html
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze_overhead import welch_diff, mean_sd

METRICS = {   # workload: (field, direction, label)
    "micro_write": ("micro_ns_per_op", "lower", "ns per 4 KB pwrite (page cache)"),
    "micro_read": ("micro_ns_per_op", "lower", "ns per 4 KB pread (page cache)"),
    "compile": ("cmd_wall_s", "lower", "git 2.43.0 make -j4 wall time (s)"),
    "rsync_big": ("cmd_wall_s", "lower", "rsync /usr/lib cold cache wall time (s)"),
    "pgbench": ("pg_tps", "higher", "pgbench TPS (8 clients, 60 s)"),
    "pgbench_lat": ("pg_lat_ms", "lower", "pgbench average latency (ms)"),
}
CONDS = ["kernel", "sensor", "full"]


def fieller(off, on):
    """95% Fieller CI of mean(on)/mean(off), independent samples, unequal variances;
    exact t quantile at the Welch df of (on - rho*off) evaluated at the point estimate."""
    try:
        from scipy.stats import t as tdist
    except Exception:
        return None, None
    ma, sa, na = mean_sd(off)
    mb, sb, nb = mean_sd(on)
    va, vb = sa * sa / na, sb * sb / nb
    rho = mb / ma
    num = (vb + rho * rho * va) ** 2
    den = (vb * vb) / (nb - 1) + (rho ** 4) * (va * va) / (na - 1)
    df = num / den if den > 0 else 1e9
    t = float(tdist.ppf(0.975, df))
    A = ma * ma - t * t * va
    B = -2 * ma * mb
    C = mb * mb - t * t * vb
    disc = B * B - 4 * A * C
    if A <= 0 or disc < 0:
        return None, None            # unbounded interval
    r1 = (-B - disc ** 0.5) / (2 * A)
    r2 = (-B + disc ** 0.5) / (2 * A)
    return min(r1, r2), max(r1, r2)


def boot_ratio(off, on, n=10000, seed=42):
    rnd = random.Random(seed)
    rs = []
    for _ in range(n):
        a = [rnd.choice(off) for _ in off]
        b = [rnd.choice(on) for _ in on]
        ma = sum(a) / len(a)
        if ma:
            rs.append(sum(b) / len(b) / ma)
    rs.sort()
    return rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]


def ok(r, wl):
    keys = {"micro_write": "micro_rc", "micro_read": "micro_rc", "compile": "compile_rc",
            "rsync_big": "rsync_rc", "pgbench": "pg_rc"}
    return r.get(keys.get(wl, "x"), 0) == 0 and "workload_error" not in r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(a.run, "records.jsonl"), encoding="utf-8") if l.strip()]
    main_r = [r for r in recs if r.get("phase") == "main"]
    errors = [r for r in recs if r.get("phase") == "error"]
    out = {"n_records": len(recs), "errors": errors, "slowdown": [], "resources": [], "sweep": [],
           "excluded": []}
    # Corrected kernel loss.  loss_pct in the records divides drops by (hooked_at_post + drops) and
    # so omits events still queued in the ring buffer when the workload ended (second-opinion
    # finding, verified on campaign v1).  Two corrected estimates:
    #   loss_after_drain = drops / (drops + hooked_after_drain - BG * drain_s), BG from idle-like
    #                      background measured in the 'kernel'-free sensor condition is not
    #                      available here, so BG is estimated from the sensor condition's
    #                      events/s at the lowest sweep rate minus that rate (see bg_ev_s);
    #   loss_vs_sensor   = drops / mean(sensor io_events) for the same workload (sensor has no drops).
    sens_ev = {}
    for r in recs:
        if r.get("cond") == "sensor" and r.get("io_events") is not None and r.get("phase") in ("main", "sweep"):
            key = (r["phase"], r["workload"], r.get("target_iops"))
            sens_ev.setdefault(key, []).append(r["io_events"])
    bg = []
    for r in recs:
        if r.get("cond") == "sensor" and r.get("phase") == "sweep" and r.get("target_iops") == 1000 and r.get("window_s"):
            bg.append(r["io_events"] / r["window_s"] - 1000)
    bg_ev_s = max(0.0, sum(bg) / len(bg)) if bg else 300.0
    out["bg_ev_s_used"] = bg_ev_s
    for r in recs:
        if r.get("cond") == "full" and r.get("drops_used") is not None:
            if r.get("hooked_after_drain") is not None and r.get("drain_s") is not None:
                den = r["drops_used"] + r["hooked_after_drain"] - bg_ev_s * r["drain_s"]
                r["loss_after_drain"] = 100.0 * r["drops_used"] / den if den > 0 else None
            se = sens_ev.get((r["phase"], r["workload"], r.get("target_iops")))
            if se:
                r["loss_vs_sensor"] = 100.0 * r["drops_used"] / (sum(se) / len(se))
            if r.get("events_processed") is not None and r.get("window_s"):
                r["infer_ev_per_s"] = r["events_processed"] / r["window_s"]
                r["py_queue_at_post"] = (r.get("hooked") or 0) - r["events_processed"]
    for key, (field, direction, label) in METRICS.items():
        wl = "pgbench" if key.startswith("pgbench") else key
        def vals(c):
            v = []
            for r in main_r:
                if r["workload"] == wl and r["cond"] == c:
                    if ok(r, wl) and r.get(field) is not None:
                        v.append(float(r[field]))
                    else:
                        out["excluded"].append({"workload": wl, "cond": c, "rep": r.get("rep")})
            return v
        off = vals("off")
        if not off:
            continue
        for c in CONDS:
            on = vals(c)
            if len(on) < 2 or len(off) < 2:
                continue
            mo, so, no = mean_sd(off)
            mn, sn, nn = mean_sd(on)
            d, lo, hi = welch_diff(off, on)
            sign = 1 if direction == "lower" else -1      # positive = worse
            rel = sign * d / mo * 100
            rlo, rhi = sorted([sign * lo / mo * 100, sign * hi / mo * 100])
            blo, bhi = boot_ratio(off, on)
            flo, fhi = fieller(off, on)
            frel = sorted([sign * (flo - 1) * 100, sign * (fhi - 1) * 100]) if flo is not None else [None, None]
            brel = sorted([sign * (blo - 1) * 100, sign * (bhi - 1) * 100])
            out["slowdown"].append({"metric": key, "label": label, "cond": c,
                                    "off_mean": mo, "off_sd": so, "n_off": no,
                                    "on_mean": mn, "on_sd": sn, "n_on": nn,
                                    "abs_diff": d, "abs_lo": lo, "abs_hi": hi,
                                    "overhead_pct": rel, "welch_lo": rlo, "welch_hi": rhi,
                                    "boot_lo": brel[0], "boot_hi": brel[1],
                                    "fieller_lo": frel[0], "fieller_hi": frel[1]})
    for wl in ["micro_write", "micro_read", "compile", "rsync_big", "pgbench"]:
        for c in ["off"] + CONDS:
            rs = [r for r in main_r if r["workload"] == wl and r["cond"] == c]
            if not rs:
                continue
            def col(k):
                v = [r[k] for r in rs if r.get(k) is not None]
                return (round(statistics.mean(v), 3), round(max(v), 3), len(v)) if v else None
            out["resources"].append({"workload": wl, "cond": c, "n": len(rs),
                                     "sys_busy_pct": col("sys_busy_pct"), "proc_cpu_pct": col("proc_cpu_pct"),
                                     "rss_peak_kb": col("rss_peak_sampled_kb"), "loss_pct": col("loss_pct"), "loss_after_drain": col("loss_after_drain"),
                                     "loss_vs_sensor": col("loss_vs_sensor"), "infer_ev_per_s": col("infer_ev_per_s"),
                                     "unprocessed_pct": col("unprocessed_pct"),
                                     "emitted_ev_per_s": col("emitted_ev_per_s"),
                                     "consumed_ev_per_s": col("consumed_ev_per_s"),
                                     "alert_lines": sum((r.get("alert_lines") or 0) for r in rs),
                                     "suppressed_lines": sum((r.get("suppressed_lines") or 0) for r in rs),
                                     "canary_ms": col("canary_ms")})
    sw = [r for r in recs if r.get("phase") == "sweep"]
    for rate in sorted({r.get("target_iops") for r in sw if r.get("target_iops")}):
        row = {"target_iops": rate}
        for c in ["off"] + CONDS:
            rs = [r for r in sw if r.get("target_iops") == rate and r["cond"] == c]
            def ms(k):
                v = [float(r[k]) for r in rs if r.get(k) is not None]
                if not v:
                    return None
                m, s, n = mean_sd(v)
                return {"mean": round(m, 3), "sd": round(s, 3), "n": n, "min": min(v), "max": max(v)}
            row[c] = {"write_iops": ms("write_iops"), "loss_pct": ms("loss_pct"),
                      "loss_after_drain": ms("loss_after_drain"), "loss_vs_sensor": ms("loss_vs_sensor"),
                      "infer_ev_per_s": ms("infer_ev_per_s"), "py_queue_at_post": ms("py_queue_at_post"),
                      "unprocessed_pct": ms("unprocessed_pct"), "proc_cpu_pct": ms("proc_cpu_pct"),
                      "emitted_ev_per_s": ms("emitted_ev_per_s")}
        out["sweep"].append(row)
    od = a.out or a.run
    json.dump(out, open(os.path.join(od, "v2_tables.json"), "w"), indent=1, default=str)
    # plain-text print
    print("records", len(recs), "errors", len(errors), "excluded", len(out["excluded"]))
    for s in out["slowdown"]:
        print("%-12s %-6s off=%.4g on=%.4g (n=%d/%d) overhead=%+.1f%% welch[%+.1f,%+.1f] boot[%+.1f,%+.1f] fieller[%s,%s] abs=%+.4g"
              % (s["metric"], s["cond"], s["off_mean"], s["on_mean"], s["n_off"], s["n_on"],
                 s["overhead_pct"], s["welch_lo"], s["welch_hi"], s["boot_lo"], s["boot_hi"], "-" if s["fieller_lo"] is None else "%+.1f" % s["fieller_lo"],
                 "-" if s["fieller_hi"] is None else "%+.1f" % s["fieller_hi"], s["abs_diff"]))
    for r in out["resources"]:
        print("RES", r["workload"], r["cond"], "cpu", r["proc_cpu_pct"], "loss", r["loss_pct"], "loss_corr", r["loss_after_drain"], r["loss_vs_sensor"], "infer", r["infer_ev_per_s"],
              "unproc", r["unprocessed_pct"], "alerts", r["alert_lines"], r["suppressed_lines"])
    for r in out["sweep"]:
        print("SWEEP", r["target_iops"], {c: (r[c]["loss_pct"] or {}).get("mean") for c in CONDS},
              {c: (r[c]["write_iops"] or {}).get("mean") for c in ["off"] + CONDS})


if __name__ == "__main__":
    main()
