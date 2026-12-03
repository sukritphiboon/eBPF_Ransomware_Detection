"""Aggregate replay_loss_<Family>.json files: validation gate (p=0 vs Task A) and detection under loss.
Usage: python aggregate_replay.py <dir_with_replay_jsons> <mbd3_ref_dir>"""
import json, os, sys, glob
import numpy as np
d, ref = sys.argv[1], sys.argv[2]
FAMS = []
rows = {}
gate = {}
pooled = {}
for f in sorted(glob.glob(os.path.join(d, "replay_loss_*.json"))):
    J = json.load(open(f)); fam = J["family"]; FAMS.append(fam)
    V = J["variants"]
    base = V.get("p0.00_none_s0")
    R = json.load(open(os.path.join(ref, "mbd3_multi_%s.json" % fam)))
    fcref = R["by_threshold"]["0.3"]["first_cross"]
    if base is not None:
        tp = sum(1 for x in base.values() if x["fc_chunk"] is not None)
        fn = len(base) - tp
        kb = sorted(x["fc_bytes"] / 1024.0 for x in base.values() if x["fc_bytes"] is not None)
        kb_ref = sorted(x for x in fcref["per_process_kb"] if x is not None)
        same_n = len(base) == R["n_malware_procs"]
        match = (tp == fcref["TP"] and fn == fcref["FN"] and len(kb) == len(kb_ref)
                 and all(abs(a - b) < 0.01 for a, b in zip(kb, kb_ref)))
        gate[fam] = {"procs": len(base), "ref_procs": R["n_malware_procs"], "TP": tp, "FN": fn,
                     "ref_TP": fcref["TP"], "ref_FN": fcref["FN"], "kb_match": match}
    for vk, r in V.items():
        p = vk.split("_")[0]; pat = vk.split("_")[1]
        key = (p, pat)
        n_ref = R["n_malware_procs"]
        tp = sum(1 for x in r.values() if x["fc_chunk"] is not None)
        tps = sum(1 for x in r.values() if x["sus_chunk"] is not None)
        # processes that vanished (too few events after loss) count as missed
        fn = n_ref - tp
        kbs = [x["fc_bytes"] / 1024.0 for x in r.values() if x["fc_bytes"] is not None]
        kbss = [x["sus_bytes"] / 1024.0 for x in r.values() if x["sus_bytes"] is not None]
        rows.setdefault((fam,) + key, []).append({"TP": tp, "FN": fn, "TP_sus": tps, "FN_sus": n_ref - tps,
                                                   "kb": kbs, "kb_sus": kbss, "n": n_ref, "seen": len(r)})
out = {"gate": gate, "per_family": {}, "pooled": {}}
keys = sorted({k[1:] for k in rows})
for key in keys:
    seeds = max(len(rows.get((fam,) + key, [])) for fam in FAMS)
    pool = []
    for s in range(seeds):
        TP = FN = TPs = FNs = 0; KB = []; KBs = []
        for fam in FAMS:
            lst = rows.get((fam,) + key, [])
            if s >= len(lst): continue
            x = lst[s]; TP += x["TP"]; FN += x["FN"]; TPs += x["TP_sus"]; FNs += x["FN_sus"]; KB += x["kb"]; KBs += x["kb_sus"]
        pool.append({"TP": TP, "FN": FN, "MDR": 100.0 * FN / (TP + FN), "MBD3_kb": float(np.percentile(KB, 75)) if KB else None,
                     "TP_sus": TPs, "MDR_sus": 100.0 * FNs / (TPs + FNs), "MBD3_sus_kb": float(np.percentile(KBs, 75)) if KBs else None})
    out["pooled"]["%s_%s" % key] = pool
    for fam in FAMS:
        lst = rows.get((fam,) + key, [])
        out["per_family"].setdefault(fam, {})["%s_%s" % key] = [
            {"FN": x["FN"], "n": x["n"], "MBD3_kb": float(np.percentile(x["kb"], 75)) if x["kb"] else None,
             "FN_sus": x["FN_sus"]} for x in lst]
json.dump(out, open(os.path.join(d, "replay_summary.json"), "w"), indent=1)
print("GATE (p=0 vs Task A):")
for fam, g in gate.items(): print("  %-11s %s" % (fam, g))
print("POOLED:")
for k, pool in out["pooled"].items():
    m = [x["MDR"] for x in pool]; b = [x["MBD3_kb"] for x in pool if x["MBD3_kb"] is not None]
    ms = [x["MDR_sus"] for x in pool]; bs = [x["MBD3_sus_kb"] for x in pool if x["MBD3_sus_kb"] is not None]
    print("  %-14s seeds=%d MDR=%s (%.2f-%.2f) MBD3_P75=%.0f KB (%.0f-%.0f) | sustained3 MDR=%.2f MBD3=%.0f KB"
          % (k, len(pool), "%.2f" % np.mean(m), min(m), max(m), np.mean(b), min(b), max(b), np.mean(ms), np.mean(bs) if bs else -1))
