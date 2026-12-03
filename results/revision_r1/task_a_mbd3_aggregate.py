"""
Aggregate the 14 per-family MBD3 re-run files (mbd3/mbd3_multi_<Family>.json) into
operating-point tables. Read-only on inputs; writes task_a_mbd3_all_thresholds.json.

MBD3 = P75 of cumulative WRITE bytes (KB) per process up to first detection; pooled = over all
detected malware processes of all 14 families. 'first_cross' = first chunk with prob >= t.
'sustained3' = first chunk at which 3 consecutive chunks are all >= t (alert at the 3rd).
ASCII only (Windows cp874 safe).
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MB = HERE / "mbd3"
FAMS = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire", "Lockbit", "Monti",
        "Nitrogen", "RAWorld", "RansomEXX", "Royal", "Sodinokibi", "SougoLock"]
THS = [str(t) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)]

data, problems = {}, []
for f in FAMS:
    p = MB / f"mbd3_multi_{f}.json"
    if not p.exists():
        problems.append(f"missing file: {p.name}")
        continue
    data[f] = json.loads(p.read_text(encoding="utf-8"))

# ---- gates ----
gates = {}
for f, d in data.items():
    g1 = bool(d.get("gate_matches_stored_0.30"))
    g2d = d.get("gate_tpfn_vs_saved_probs") or {}
    g2 = bool(g2d) and all(a == b for a, b in g2d.values())
    n_ok = d["n_malware_procs"] == len(d["metadata"]) == len(d["by_threshold"]["0.3"]["first_cross"]["per_process_kb"])
    gates[f] = {"gate1_matches_stored_0.30": g1, "gate2_tpfn_vs_saved_probs": g2, "n_procs": d["n_malware_procs"], "n_consistent": n_ok}
    if not (g1 and g2 and n_ok):
        problems.append(f"gate failed: {f} {gates[f]}")

stored = json.loads((HERE / "task_a_operating_points.json").read_text(encoding="utf-8"))
st30 = stored["operating_points"]["a_stage1_0.30"]

def pctl(xs, q=75):
    return None if not xs else round(float(np.percentile(xs, q)), 1)

out = {"families": sorted(data), "n_families": len(data), "gates": gates, "problems": problems, "by_threshold": {}}
tot_n = sum(d["n_malware_procs"] for d in data.values())
out["n_malware_procs_total"] = tot_n

for t in THS:
    row = {}
    for mode in ("first_cross", "sustained3"):
        det_all, tp, fn = [], 0, 0
        per_fam = {}
        mdr_f = []
        for f, d in data.items():
            r = d["by_threshold"][t][mode]
            kb = [x for x in r["per_process_kb"] if x is not None]
            det_all += kb
            tp += r["TP"]; fn += r["FN"]
            per_fam[f] = {"TP": r["TP"], "FN": r["FN"], "p75_kb": r["p75_kb"]}
            n = r["TP"] + r["FN"]
            if n:
                mdr_f.append(r["FN"] / n)
        row[mode] = {"TP": tp, "FN": fn, "MDR_pooled": fn / (tp + fn) if tp + fn else None,
                     "MDR_mean_of_families": float(np.mean(mdr_f)) if mdr_f else None,
                     "P75_KB_pooled": pctl(det_all), "n_detected": len(det_all), "per_family": per_fam}
    out["by_threshold"][t] = row

# ---- gate 3: reproduce the stored pooled / per-family 0.30 numbers ----
r30 = out["by_threshold"]["0.3"]["first_cross"]
chk = {
    "TP": (r30["TP"], st30["pooled"]["TP"]),
    "FN": (r30["FN"], st30["pooled"]["FN"]),
    "P75_KB_pooled": (r30["P75_KB_pooled"], round(st30["MBD3_P75_KB_pooled"], 1)),
}
fam_mismatch = []
for f, v in st30["MBD3_P75_KB_per_family"].items():
    new = r30["per_family"].get(f, {}).get("p75_kb")
    if (v is None) != (new is None) or (v is not None and abs(v - new) > 0.11):
        fam_mismatch.append((f, v, new))
out["gate3_reproduces_stored_0.30"] = {"pooled": chk, "pooled_ok": all(a == b for a, b in chk.values()), "family_mismatches": fam_mismatch}
if not out["gate3_reproduces_stored_0.30"]["pooled_ok"] or fam_mismatch:
    out["problems"].append("gate3 (stored 0.30 reproduction) mismatch: %s %s" % (chk, fam_mismatch))

(HERE / "task_a_mbd3_all_thresholds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

# ---- print ----
print("families loaded: %d/14, procs total: %d" % (len(data), tot_n))
print("gates all ok:", all(g["gate1_matches_stored_0.30"] and g["gate2_tpfn_vs_saved_probs"] and g["n_consistent"] for g in gates.values()),
      "| gate3 pooled reproduces stored 0.30:", out["gate3_reproduces_stored_0.30"]["pooled_ok"], chk)
print("problems:", out["problems"] or "none")
print("\nthr   | first_cross: TP  FN  MDR%%  P75_KB   | sustained3: TP  FN  MDR%%  P75_KB")
for t in THS:
    a, b = out["by_threshold"][t]["first_cross"], out["by_threshold"][t]["sustained3"]
    print("%-5s | %4d %4d %5.1f %9s | %4d %4d %5.1f %9s" % (t, a["TP"], a["FN"], 100 * a["MDR_pooled"], a["P75_KB_pooled"], b["TP"], b["FN"], 100 * b["MDR_pooled"], b["P75_KB_pooled"]))
print("\nPer family at 0.85 (first_cross | sustained3): TP/FN, P75 KB")
for f in sorted(data):
    a = out["by_threshold"]["0.85"]["first_cross"]["per_family"][f]
    b = out["by_threshold"]["0.85"]["sustained3"]["per_family"][f]
    print("%-11s %3d/%-3d %10s | %3d/%-3d %10s" % (f, a["TP"], a["FN"], a["p75_kb"], b["TP"], b["FN"], b["p75_kb"]))
sys.exit(1 if out["problems"] else 0)
