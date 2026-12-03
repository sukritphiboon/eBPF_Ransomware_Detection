#!/usr/bin/env python3
"""
analyze_overhead.py - turn the raw records of run_overhead.py into tables.

Standard library only; can run on the host or in the cloud workspace.
It never invents a number: every value printed is computed from records.jsonl.

Usage:
    python analyze_overhead.py runs/<folder> [runs/<folder2> ...] [--out outdir]
Writes overhead_summary.html and overhead_tables.json into --out (default: the first folder).
"""

import argparse
import html
import json
import math
import os
import statistics
import sys

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
       9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000}


def t_crit(df):
    """Two-sided 95% t value; uses the table row at or below df (slightly conservative)."""
    df = max(1.0, df)
    keys = sorted(T95)
    use = keys[0]
    for k in keys:
        if k <= df:
            use = k
    return 1.96 if df > 60 else T95[use]


def mean_sd(xs):
    n = len(xs)
    if n == 0:
        return None, None, 0
    m = sum(xs) / n
    sd = statistics.stdev(xs) if n > 1 else 0.0
    return m, sd, n


def welch_diff(a, b):
    """diff = mean(b) - mean(a) with a 95% CI (Welch). Returns (diff, lo, hi) or None."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    ma, sa, _ = mean_sd(a)
    mb, sb, _ = mean_sd(b)
    va, vb = sa * sa / na, sb * sb / nb
    se = math.sqrt(va + vb)
    if se == 0:
        return mb - ma, mb - ma, mb - ma
    df = (va + vb) ** 2 / ((va * va) / (na - 1) + (vb * vb) / (nb - 1))
    h = t_crit(df) * se
    return mb - ma, mb - ma - h, mb - ma + h


def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "-"
    if isinstance(x, int):
        return str(x)
    return ("%." + str(nd) + "f") % x


def sum_or_dash(xs, nd=0):
    """Sum of a list, but '-' when there is no data (a missing counter must not read as 0)."""
    return "-" if not xs else fmt(sum(xs), nd)


def max_or_dash(xs, nd=2):
    return "-" if not xs else fmt(max(xs), nd)


def ms(xs, nd=2):
    m, sd, n = mean_sd(xs)
    return "-" if m is None else "%s ± %s (n=%d)" % (fmt(m, nd), fmt(sd, nd), n)


# ----------------------------------------------------------------------------
LOAD_WARNINGS = []
GATES = []


def load(paths):
    recs, blocks, env = [], [], None
    modes = set()
    for p in paths:
        d = p if os.path.isdir(p) else os.path.dirname(p)
        rf = os.path.join(d, "records.jsonl") if os.path.isdir(p) else p
        with open(rf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("phase") == "quiet_gate":      # not a measurement; kept for the warnings below
                    GATES.append(r)
                    continue
                (blocks if r.get("phase") == "block" else recs).append(r)
        ef = os.path.join(d, "env.json")
        if os.path.exists(ef):
            with open(ef, "r", encoding="utf-8") as f:
                e = json.load(f)
            modes.add(e.get("mode"))
            if env is None:
                env = e
    if len(modes) > 1:
        LOAD_WARNINGS.append("ข้อมูลที่รวมกันมาจากโหมดต่างกัน (%s) อย่ารวม smoke กับรอบจริง" % ", ".join(sorted(map(str, modes))))
    if env and env.get("mode") == "smoke":
        LOAD_WARNINGS.append("ผลนี้มาจากโหมด smoke (ทดสอบระบบ) ไม่ใช่รอบวัดจริง ห้ามนำตัวเลขไปใช้ในบทความ")
    for g in GATES:
        if g.get("skipped"):
            LOAD_WARNINGS.append("รันด้วย --allow-noisy: ไม่ได้รอให้เครื่องสงบก่อนวัด ตัวเลขอาจมีงานเบื้องหลังปน")
        elif g.get("ok") is False:
            LOAD_WARNINGS.append("เครื่องไม่เคยสงบ (loadavg1=%s) แต่มีข้อมูลอยู่ ตรวจที่มาก่อนใช้" % g.get("loadavg1"))
    bad = [r for r in recs if r.get("counter_inconsistent")]
    if bad:
        LOAD_WARNINGS.append("%d รันมี unprocessed%% ดิบติดลบมากกว่า 1%% (ตัวนับอ่านไม่พร้อมกัน) รายงานเป็น 0 แล้ว "
                             "ไม่ควรใช้ค่า unprocessed%% ของรันเหล่านั้นเป็นหลักฐาน" % len(bad))
    low = [r for r in recs if (r.get("root_free_mb") is not None and r["root_free_mb"] < 300)]
    if low:
        LOAD_WARNINGS.append("%d รันเกิดตอนพื้นที่ว่างของ / ต่ำกว่า 300 MB ตรวจว่าผลไม่เพี้ยน" % len(low))
    return recs, blocks, env


def run_ok(r):
    """False for a run whose workload failed (a fast-failing job would lower the mean time)."""
    if r.get("workload_error") or r.get("fio_parse_error"):
        return False
    if r.get("fio_rc") not in (None, 0):
        return False
    if any(x not in (0, 1) for x in r.get("tar_rcs", [])):
        return False
    if any(x not in (0, 24) for x in r.get("rsync_rcs", [])):
        return False
    if r.get("sim_rc") not in (None, 0):
        return False
    return True


def sel(recs, phase=None, workload=None, cond=None, **kw):
    out = []
    for r in recs:
        if phase and r.get("phase") != phase:
            continue
        if workload and r.get("workload") != workload:
            continue
        if cond and r.get("cond") != cond:
            continue
        if any(r.get(k) != v for k, v in kw.items()):
            continue
        out.append(r)
    return out


def vals(recs, f):
    out = []
    for r in recs:
        v = f(r)
        if v is None:
            continue
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            continue
        out.append(v)
    return out


def total_iops(r):
    a, b = r.get("read_iops"), r.get("write_iops")
    if a is None and b is None:
        return None
    return (a or 0.0) + (b or 0.0)


def key(k):
    return lambda r: r.get(k)


# (workload, label, getter, direction, kind)
SPECS = [
    ("fio_seq", "เวลาเขียนไฟล์ต่อเนื่อง 4 KB (วินาที)", key("wall_s"), "lower", "rel"),
    ("fio_randrw", "IOPS รวม (read+write)", total_iops, "higher", "rel"),
    ("fio_randrw", "latency p99 ของ write (us)", key("write_clat_p99_us"), "lower", "rel"),
    ("tar", "เวลา tar /usr/share/doc (วินาที, เฉพาะคำสั่ง)", lambda r: r.get("cmd_wall_s", r.get("wall_s")), "lower", "rel"),
    ("rsync", "เวลา rsync /usr/share/doc (วินาที, เฉพาะคำสั่ง)", lambda r: r.get("cmd_wall_s", r.get("wall_s")), "lower", "rel"),
    ("idle", "CPU รวมของเครื่องตอนว่าง (%)", key("sys_busy_pct"), "lower", "abs"),
]


def slowdown_table(recs):
    rows = []
    for wl, label, getter, direction, kind in SPECS:
        off = vals(sel(recs, "main", wl, "off"), getter)
        for cond in ("sensor", "full"):
            on = vals(sel(recs, "main", wl, cond), getter)
            if not off and not on:
                continue
            row = {"workload": wl, "metric": label, "cond": cond,
                   "off": ms(off), "on": ms(on), "kind": kind, "direction": direction}
            mo = mean_sd(off)[0]
            mn = mean_sd(on)[0]
            w = welch_diff(off, on)
            if mo is not None and mn is not None:
                if kind == "rel" and mo != 0:
                    d = (mn - mo) / mo * 100.0
                    lo = hi = None
                    if w:
                        lo, hi = w[1] / mo * 100.0, w[2] / mo * 100.0
                    if direction == "higher":
                        d = -d
                        if lo is not None:
                            lo, hi = -hi, -lo
                    row.update({"overhead": d, "ci_lo": lo, "ci_hi": hi, "unit": "%"})
                elif kind == "abs":
                    d = mn - mo
                    row.update({"overhead": d, "ci_lo": w[1] if w else None,
                                "ci_hi": w[2] if w else None, "unit": "จุด % (percentage points)"})
            rows.append(row)
    return rows


def resource_table(recs):
    rows = []
    for wl in sorted({r["workload"] for r in recs if r.get("phase") == "main"}):
        for cond in ("off", "sensor", "full"):
            rr = sel(recs, "main", wl, cond)
            if not rr:
                continue
            flagged = [(r.get("alert_lines") or 0) + (r.get("suppressed_lines") or 0) for r in rr
                       if r.get("alert_lines") is not None]
            peaks = [x / 1024.0 for x in vals(rr, key("rss_peak_sampled_kb"))]
            srcs = sorted({str(r.get("drops_src")) for r in rr if r.get("drops_src")})
            rows.append({
                "workload": wl, "cond": cond, "n": len(rr),
                "proc_cpu_pct": ms(vals(rr, key("proc_cpu_pct"))),
                "cpu_s_per_kev": ms(vals(rr, key("cpu_s_per_kev")), 4),
                "sys_busy_pct": ms(vals(rr, key("sys_busy_pct"))),
                "rss_mb_end": ms([x / 1024.0 for x in vals(rr, key("rss_kb_end"))], 1),
                "rss_peak_mb": max_or_dash(peaks, 1),
                "consumed_ev_s": ms(vals(rr, key("consumed_ev_per_s")), 0),
                "drops_total": sum_or_dash(vals(rr, key("drops_used"))),
                "loss_pct_max": max_or_dash(vals(rr, key("loss_pct")), 4),
                "unprocessed_pct_max": max_or_dash(vals(rr, key("unprocessed_pct")), 3),
                "flagged_total": sum_or_dash(flagged) if cond == "full" else "-",
                "drops_src": ", ".join(srcs) if srcs else "-",
            })
    return rows


def block_table(blocks):
    rows = []
    for cond in ("sensor", "full"):
        bb = [b for b in blocks if b.get("cond") == cond]
        if not bb:
            continue
        maps = next((b.get("bpf_maps") for b in bb if b.get("bpf_maps")), None) or []
        rows.append({
            "cond": cond, "n": len(bb),
            "startup_s": ms(vals(bb, key("startup_s")), 1),
            "rss_mb_ready": ms([x / 1024.0 for x in vals(bb, key("rss_kb_ready"))], 1),
            "bpf_maps": "; ".join("%s: max_entries=%s memlock=%s" % (
                m.get("name"), m.get("max_entries"), m.get("bytes_memlock")) for m in maps) or "-",
        })
    return rows


def sweep_table(recs):
    rates = sorted({r.get("target_iops") for r in recs if r.get("phase") == "sweep"
                    and r.get("target_iops") is not None})
    rows = []
    first_drop = {"sensor": None, "full": None}
    for rate in rates:
        row = {"target_iops": rate}
        for cond in ("off", "sensor", "full"):
            rr = sel(recs, "sweep", None, cond, target_iops=rate)
            row[cond + "_write_iops"] = ms(vals(rr, key("write_iops")), 0)
            if cond != "off":
                row[cond + "_emitted_ev_s"] = ms(vals(rr, key("emitted_ev_per_s")), 0)
                row[cond + "_loss_pct"] = ms(vals(rr, key("loss_pct")), 4)
                row[cond + "_drops"] = sum_or_dash(vals(rr, key("drops_used")))
                row[cond + "_proc_cpu"] = ms(vals(rr, key("proc_cpu_pct")), 1)
                lp = vals(rr, key("loss_pct"))
                if lp and max(lp) > 0 and first_drop[cond] is None:
                    first_drop[cond] = rate
            if cond == "full":
                row["full_drain_s"] = ms(vals(rr, key("drain_s")), 1)
                fr = []
                for r in rr:
                    h, p = r.get("hooked_after_drain"), r.get("events_processed_after_drain")
                    if h and p is not None:
                        fr.append(100.0 * p / h)
                row["full_processed_pct"] = ms(fr, 2)
        rows.append(row)
    return rows, first_drop


def prog_table(recs):
    out = []
    for cond in ("sensor", "full"):
        rr = sel(recs, "bpfstats", None, cond)
        names = sorted({n for r in rr for n in (r.get("prog_stats") or {})})
        for n in names:
            have = [r for r in rr if n in (r.get("prog_stats") or {})]
            ns = [r["prog_stats"][n].get("ns_per_call") for r in have]
            cnt = [r["prog_stats"][n].get("run_cnt") for r in have]
            cpu = [100.0 * r["prog_stats"][n].get("run_time_ns", 0) / 1e9 / r["wall_s"]
                   for r in have if r.get("wall_s")]
            miss = [r["prog_stats"][n].get("recursion_misses") for r in have]
            out.append({"cond": cond, "prog": n,
                        "ns_per_call": ms([x for x in ns if x is not None], 0),
                        "calls": ms([x for x in cnt if x is not None], 0),
                        "probe_cpu_pct": ms(cpu, 3),
                        "recursion_misses": sum_or_dash([x for x in miss if x is not None])})
        if rr:
            tot = []
            for r in rr:
                if r.get("wall_s") and r.get("prog_stats"):
                    tot.append(100.0 * sum(v.get("run_time_ns", 0) for v in r["prog_stats"].values())
                               / 1e9 / r["wall_s"])
            out.append({"cond": cond, "prog": "(all hooks)", "ns_per_call": "-", "calls": "-",
                        "probe_cpu_pct": ms(tot, 3), "recursion_misses": "-"})
    return out


def canary_table(recs):
    rows = []
    allv = vals(sel(recs, "main"), key("canary_ms"))
    for cond in ("off", "sensor", "full"):
        v = vals(sel(recs, "main", None, cond), key("canary_ms"))
        m, sd, n = mean_sd(v)
        rows.append({"cond": cond, "canary_ms": ms(v, 1),
                     "cv_pct": fmt(sd / m * 100.0, 1) if m else "-"})
    m, sd, n = mean_sd(allv)
    return rows, (sd / m * 100.0 if m else None)


# ----------------------------------------------------------------------------
def table_html(headers, rows, keys):
    h = "".join("<th>%s</th>" % html.escape(x) for x in headers)
    b = ""
    for r in rows:
        b += "<tr>" + "".join("<td>%s</td>" % html.escape(str(r.get(k, "-"))) for k in keys) + "</tr>"
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (h, b)


CSS = """
body{font-family:-apple-system,Segoe UI,Tahoma,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;
color:#1b1f23;background:#fff;line-height:1.55}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #d0d7de;padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:.85rem;margin:8px 0 16px}
th,td{border:1px solid #d0d7de;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f6f8fa}.note{background:#fff8c5;border:1px solid #d4a72c;padding:8px 12px;border-radius:6px;font-size:.9rem}
.small{color:#57606a;font-size:.85rem}code{background:#f6f8fa;padding:1px 4px;border-radius:4px}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}th{background:#161b22}
th,td{border-color:#30363d}.note{background:#3a2f00;border-color:#9e6a03}code{background:#161b22}
h2{border-color:#30363d}.small{color:#9da7b3}}
"""


def build_html(T, env):
    p = []
    p.append("<!doctype html><html lang='th'><head><meta charset='utf-8'>"
             "<meta name='viewport' content='width=device-width,initial-scale=1'>"
             "<title>Sensor overhead summary</title><style>%s</style></head><body>" % CSS)
    p.append("<h1>ผลวัด overhead ของ sensor (Task C)</h1>")
    if env:
        p.append("<p class='small'>เครื่องวัด: %s | CPU %s | %s core | RAM %s MB | virt=%s | kernel %s | "
                 "โหมด=%s | วันที่ %s</p>" % (
                     html.escape(str(env.get("os_release", "").split("\n")[0])),
                     html.escape(str(env.get("cpu_model", "-"))), env.get("nproc"),
                     fmt((env.get("mem_total_kb") or 0) / 1024.0, 0), html.escape(str(env.get("virt"))),
                     html.escape(str((env.get("uname") or {}).get("release"))),
                     env.get("mode"), html.escape(str(env.get("date")))))
        p.append("<p class='small'>ring buffer ที่ใช้ตอนวัด = %s MB (อ่านจาก %s) | cfg sha256 = %s</p>" % (
            env.get("ringbuf_mb_used"), html.escape(str(env.get("cfg_path"))),
            html.escape(str(env.get("cfg_sha256"))[:16])))
    for w in T.get("warnings", []):
        p.append("<div class='note'><b>คำเตือน:</b> %s</div>" % html.escape(w))
    if T.get("excluded_runs"):
        p.append("<div class='note'><b>ตัดรอบที่ workload ล้มเหลวออก %d รอบ</b> (ไม่นับในตาราง): %s</div>" % (
            len(T["excluded_runs"]), html.escape("; ".join(T["excluded_runs"][:12]))))
    p.append("<div class='note'><b>อ่านก่อน:</b> ตัวเลขทั้งหมดมาจากการวัดบนเครื่องเดียว (ดูชนิดเครื่องใน env.json: virt) "
             "จำนวนรอบจำกัด จึงใช้อ้างได้เฉพาะ \"บน VM รุ่นนี้\" เท่านั้น เงื่อนไข <code>sensor</code> = "
             "BPF program ตัวเดียวกับ service + ดึง event ทิ้งด้วย callback ว่าง (ไม่มีโมเดล) | "
             "<code>full</code> = โค้ด service จริง (trace_dashboard.py) โดยเปลี่ยนเฉพาะ alert.action เป็น log "
             "| <code>off</code> = ไม่โหลด eBPF</div>")

    p.append("<h2>1) เครื่องช้าลงเท่าไร (เทียบกับ off)</h2>")
    p.append("<p class='small'>บวก = ช้าลง/แย่ลง ช่วงในวงเล็บคือ 95% CI ของความต่างค่าเฉลี่ย (Welch) "
             "ถ้า CI คร่อม 0 แปลว่าแยกไม่ออกจากความแกว่งของการวัด</p>")
    rows = []
    for r in T["slowdown"]:
        ci = "-" if r.get("ci_lo") is None else "[%s, %s]" % (fmt(r["ci_lo"]), fmt(r["ci_hi"]))
        rows.append({"workload": r["workload"], "metric": r["metric"], "cond": r["cond"], "off": r["off"],
                     "on": r["on"], "ov": "%s %s" % (fmt(r.get("overhead")), r.get("unit", "")), "ci": ci})
    p.append(table_html(["workload", "ตัวชี้วัด", "เงื่อนไข", "off", "เปิด", "ส่วนต่าง", "95% CI"], rows,
                        ["workload", "metric", "cond", "off", "on", "ov", "ci"]))

    p.append("<h2>2) ทรัพยากรที่ sensor ใช้ (ช่วงที่รัน workload)</h2>")
    p.append("<p class='small'>CPU process % = % ของ 1 core ของ process นั้นทั้งหมด (ทุก thread) ในช่วงวัด "
             "ไม่รวมเวลาที่ kernel ใช้รัน hook ซึ่งถูกนับกับ process ที่ถูก trace (ดูหัวข้อ 5) | "
             "CPU วินาทีต่อ 1,000 event ของ full รวมงานที่ค้างหลัง workload จบ | "
             "<b>loss% = drop ที่ ring buffer ของ BPF เท่านั้น</b> ส่วน unprocessed% = event ที่ service รับแล้วแต่ไม่ถูก "
             "ประมวลผล (queue ฝั่ง Python ล้น + ตัวกรองปกติ + process ที่ถูก alert/suppress ไปแล้ว) ใช้เป็นขอบบนของการสูญเสียฝั่ง user-space | "
             "RSS peak = ค่าสูงสุดจากการสุ่มทุก 1 วินาที | flagged = จำนวนครั้งที่ detector ติด ALERT/SUPPRESSED "
             "ใส่ process ของ benchmark (ถ้า > 0 CPU ของ full ในรอบนั้นต่ำกว่าจริง) | แหล่งตัวเลข drop อยู่ในคอลัมน์สุดท้าย</p>")
    p.append(table_html(["workload", "เงื่อนไข", "n", "CPU process %", "CPU s / 1k event", "CPU เครื่อง %", "RSS ท้ายรอบ (MB)",
                         "RSS peak (MB)", "event/s ที่รับ", "drop BPF รวม", "loss% สูงสุด (BPF)", "unprocessed% สูงสุด",
                         "flagged", "แหล่ง drop"], T["resources"],
                        ["workload", "cond", "n", "proc_cpu_pct", "cpu_s_per_kev", "sys_busy_pct", "rss_mb_end",
                         "rss_peak_mb", "consumed_ev_s", "drops_total", "loss_pct_max", "unprocessed_pct_max",
                         "flagged_total", "drops_src"]))

    p.append("<h2>3) ตอนเริ่มระบบ และ memory ของ BPF map</h2>")
    p.append(table_html(["เงื่อนไข", "จำนวนครั้ง", "เวลาเริ่ม (s)", "RSS ตอนพร้อม (MB)", "BPF maps"], T["blocks"],
                        ["cond", "n", "startup_s", "rss_mb_ready", "bpf_maps"]))

    p.append("<h2>4) เพิ่ม rate ทีละขั้น: event เริ่มหายที่เท่าไร</h2>")
    fd = T["first_drop"]
    p.append("<p class='small'>rate แรกที่พบ drop ที่ ring buffer ของ BPF: sensor = %s, full = %s "
             "(None = ไม่พบ drop ที่ ring buffer ในช่วงที่ทดสอบ แต่ full ยังอาจเสียที่ queue ฝั่ง Python ให้ดูคอลัมน์ processed%%) | "
             "processed%% = event ที่ inference worker ประมวลผลหลังรอ drain / event ที่ callback รับ "
             "(ค่าที่ต่ำกว่า 100%% ที่ rate ต่ำสุดคือส่วนที่ถูกกรองตามปกติ ให้ดูส่วนที่ลดลงเพิ่มเมื่อ rate สูงขึ้น)</p>" % (
                 fd.get("sensor"), fd.get("full")))
    srows = T["sweep"]
    p.append(table_html(
        ["เป้า IOPS", "off: write IOPS", "sensor: write IOPS", "sensor: event/s", "sensor: loss%", "sensor: CPU%",
         "full: write IOPS", "full: event/s", "full: loss%", "full: CPU%", "full: drain (s)", "full: processed%"],
        srows,
        ["target_iops", "off_write_iops", "sensor_write_iops", "sensor_emitted_ev_s", "sensor_loss_pct",
         "sensor_proc_cpu", "full_write_iops", "full_emitted_ev_s", "full_loss_pct", "full_proc_cpu",
         "full_drain_s", "full_processed_pct"]))

    p.append("<h2>5) ต้นทุนต่อการเรียก hook ใน kernel (bpftool, ns ต่อครั้ง)</h2>")
    p.append("<p class='small'>probe CPU % = เวลาที่ hook ใช้ใน kernel (run_time_ns) ต่อวินาทีของ workload เป็น % ของ 1 core "
             "(ส่วนนี้ไม่อยู่ใน CPU ของ process ในหัวข้อ 2) | recursion_misses = จำนวนครั้งที่ hook ถูกข้ามเงียบๆ "
             "(ไม่อยู่ใน drop counter) ถ้า > 0 ต้องรายงานเพิ่ม</p>")
    p.append(table_html(["เงื่อนไข", "program", "ns ต่อครั้ง", "จำนวนครั้งที่เรียก", "probe CPU %", "recursion_misses"], T["progs"],
                        ["cond", "prog", "ns_per_call", "calls", "probe_cpu_pct", "recursion_misses"]))

    p.append("<h2>6) ตัวเช็คความนิ่งของเครื่อง (canary)</h2>")
    cv = T.get("canary_cv_all")
    p.append("<p class='small'>งาน CPU คงที่ที่รันก่อนทุกรอบ ถ้าค่าแกว่งมาก (CV สูง) แปลว่ามีงานอื่นบนเครื่องโฮสต์แย่ง CPU "
             "ตัวเลข overhead ต้องอ่านด้วยความระวัง | CV รวมทุกรอบ = %s%%</p>" % fmt(cv, 1))
    p.append(table_html(["เงื่อนไข", "canary (ms)", "CV %"], T["canary"], ["cond", "canary_ms", "cv_pct"]))
    p.append("</body></html>")
    return "\n".join(p)


def main(argv=None):
    try:                                    # Windows consoles (cp874) cannot print every character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run folder(s) or records.jsonl file(s)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    recs, blocks, env = load(a.paths)
    if not recs:
        sys.exit("no run records found")
    excluded = ["%s/%s/rep%s" % (r.get("cond"), r.get("workload"), r.get("rep")) for r in recs if not run_ok(r)]
    recs = [r for r in recs if run_ok(r)]
    if not recs:
        sys.exit("all runs failed; nothing to analyse")
    sweep, first_drop = sweep_table(recs)
    can, can_cv = canary_table(recs)
    T = {"slowdown": slowdown_table(recs), "resources": resource_table(recs), "blocks": block_table(blocks),
         "sweep": sweep, "first_drop": first_drop, "progs": prog_table(recs), "canary": can,
         "canary_cv_all": can_cv, "n_records": len(recs), "excluded_runs": excluded,
         "warnings": list(LOAD_WARNINGS)}
    out = a.out or (a.paths[0] if os.path.isdir(a.paths[0]) else os.path.dirname(a.paths[0]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "overhead_tables.json"), "w", encoding="utf-8") as f:
        json.dump(T, f, indent=1, default=str)
    with open(os.path.join(out, "overhead_summary.html"), "w", encoding="utf-8") as f:
        f.write(build_html(T, env))
    print("records: %d (excluded failed runs: %d)" % (len(recs), len(excluded)))
    for w in LOAD_WARNINGS:
        print("WARNING: " + w)
    for r in T["slowdown"]:
        print("%-11s %-8s %-48s overhead=%s %s" % (r["workload"], r["cond"], r["metric"],
                                                    fmt(r.get("overhead")), r.get("unit", "")))
    print("first drop rate: %s" % first_drop)
    print("written: %s" % os.path.join(out, "overhead_summary.html"))


if __name__ == "__main__":
    main()
