#!/usr/bin/env python3
"""Quick TRACE status monitor — run on VM."""
import json, time, urllib.request, sys

for i in range(12):
    try:
        with urllib.request.urlopen("http://localhost:8842/api/status", timeout=3) as resp:
            d = json.load(resp)
        h = d.get("total_hooked", 0)
        e = d.get("total_events", 0)
        dr = d.get("lost_events", 0)
        r = d.get("rate", 0)
        print(f"[{i+1:2d}] Hooked:{h:>12,}  Events:{e:>10,}  Dropped:{dr:>8,}  Rate:{r:>8}/s")
        procs = sorted(
            [p for p in d.get("processes", []) if p.get("events", 0) > 0],
            key=lambda x: x["events"], reverse=True,
        )
        for p in procs[:5]:
            s = "SUPP" if p.get("suppressed") else ""
            print(f"     PID={p['pid']:>6} {p['comm']:<18s} ev={p['events']:>7} "
                  f"wr={p['write_mb']}MB prob={p['prob']:.3f} {s}")
    except Exception as ex:
        print(f"[{i+1:2d}] ERROR: {ex}")
    time.sleep(5)
