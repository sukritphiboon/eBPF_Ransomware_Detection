"""Aggregate deployed_sim outputs: per-fold MDR / FP / FPR / MBD3 for the deployed rule
(0.85 on 3 consecutive full chunks + heuristic layer), under three trusted-name lists:
  full      - inference/heuristics.py as deployed (names added after inspecting LOFO false positives)
  apriori   - list as first committed on 2026-03-26 (963f064), before any LOFO false positive was seen
  crossfold - apriori + names added later, kept for fold k only if that name is the process name of
              a benign process reaching the sustained rule in another fold (rules developed on the
              other 13 folds, applied to the held-out fold)
and two extension lists (full / without the held-out family's own extensions).
Trust is decided by the process name at the chunk where the heuristic layer would alert without the
trusted-name rule (tr0); a process whose name changes later in its life is an approximation.
Rule 1b (/proc/<pid>/exe) is not evaluated offline (treated as not firing).
Usage: python analyze_deployed.py <dep_out_dir> <lofo_merged_dir> <out_json>
"""
import sys, json, os, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "inference"))
import heuristics as H

dep, lofo, outp = sys.argv[1:4]
APRIORI = {"dpkg", "dpkg-deb", "apt", "aptd", "apt-get", "apt-cache", "snap", "snapd", "packagekitd", "gpgv", "gpg",
           "rsyslogd", "journald", "systemd-journal", "journalctl", "depmod", "update-initramfs", "dkms",
           "unattended-upgr", "update-manager", "cron", "anacron", "logrotate", "firefox", "chrome", "thunderbird",
           "gnome-software", "software-center", "cp", "mv", "rsync", "tar", "gzip", "bzip2", "xz", "cat", "head",
           "tail", "less", "more", "grep", "find", "man", "info", "python3", "python", "pip", "node", "npm"}
FULL = set(H.TRUSTED_PROCESSES)
assert APRIORI <= FULL
DERIVED = FULL - APRIORI
F = sorted(os.path.basename(p)[9:-5] for p in glob.glob(os.path.join(dep, "deployed_*.json")))
D = {f: json.load(open(os.path.join(dep, f"deployed_{f}.json"))) for f in F}
NB = {}
for f in F:
    m = json.load(open(os.path.join(lofo, f"{f}.json")))
    NB[f] = int(sum(1 for y in m["labels"] if y == 0))

def dec_comm(r):
    a = r["alert"]
    for k in ("tr0_extfull", "tr0_extxfam"):
        if a.get(k): return a[k]["comm"]
    return None

# process names of benign processes reaching the sustained rule, per fold
fp_names = {f: set() for f in F}
for f in F:
    for k, r in D[f]["benign"].items():
        if r.get("alert", {}).get("noheur"):
            c = dec_comm(r) or r.get("first_comm")
            if c: fp_names[f].add(c.lower().strip())

def lists_for(f):
    other = set().union(*[fp_names[g] for g in F if g != f]) if len(F) > 1 else set()
    return {"full": FULL, "apriori": APRIORI, "crossfold": APRIORI | (DERIVED & other)}

def decide(r, lst, ext):
    """return alert dict or None for one process under (trusted list, extension list)."""
    a = r["alert"]
    if lst is None: return a["noheur"]
    a0 = a[f"tr0_{ext}"]
    if a0 is None: return None
    if a0["comm"].lower().strip() in lst: return a[f"tr1_{ext}"]
    return a0

def p75(v): return float(np.percentile(v, 75)) if v else None

out = {"notes": __doc__, "families": F, "derived_names": sorted(DERIVED), "fp_names_per_fold": {f: sorted(v) for f, v in fp_names.items()},
       "gates": {}, "per_fold": {}, "pooled": {}}
configs = [("eval_0.30_firstcross", None, None), ("sustained_only", None, "noheur")]
for lname in ("full", "apriori", "crossfold"):
    for ext in ("extfull", "extxfam"):
        configs.append((f"deployed_{lname}_{ext}", lname, ext))
pool = {c[0]: dict(TP=0, FN=0, FP=0, NB=0, bytes=[], fams_mdr=[]) for c in configs}
for f in F:
    mw = D[f]["malware"]; bn = {k: v for k, v in D[f]["benign"].items() if "alert" in v}
    out["gates"][f] = dict(malware_fc_chunk_match=sum(1 for r in mw.values() if r["gate_fc_chunk"]), n_malware=len(mw),
                           benign_gate=sum(1 for v in D[f]["benign"].values() if v.get("gate")), n_benign_085=len(D[f]["benign"]),
                           benign_ambiguous=sum(1 for v in D[f]["benign"].values() if v.get("n_matching", 1) > 1))
    L = lists_for(f); out["per_fold"][f] = {}
    for name, lname, ext in configs:
        if name.startswith("eval"):
            det = [r["fc"]["wbytes"] for r in mw.values() if r["fc"]]
            fp = None
        else:
            lst = None if lname is None else L[lname]
            e = ext if ext != "noheur" else None
            det = [];
            for r in mw.values():
                a = decide(r, lst, e) if lname else r["alert"]["noheur"]
                if a: det.append(a["wbytes"])
            fp = 0
            for r in bn.values():
                a = decide(r, lst, e) if lname else r["alert"]["noheur"]
                if a: fp += 1
        n = len(mw); tp = len(det)
        rec = dict(TP=tp, FN=n - tp, MDR=100 * (n - tp) / n, MBD3_P75_KB=p75([b / 1024 for b in det]), FP=fp,
                   FPR=(100 * fp / NB[f]) if fp is not None else None)
        out["per_fold"][f][name] = rec
        P = pool[name]; P["TP"] += tp; P["FN"] += n - tp; P["NB"] += NB[f]; P["bytes"] += [b / 1024 for b in det]
        P["fams_mdr"].append(rec["MDR"])
        if fp is not None: P["FP"] += fp
for name, P in pool.items():
    out["pooled"][name] = dict(TP=P["TP"], FN=P["FN"], MDR=100 * P["FN"] / (P["TP"] + P["FN"]), MDR_mean_of_families=float(np.mean(P["fams_mdr"])),
                               MBD3_P75_KB=p75(P["bytes"]), FP=None if name.startswith("eval") else P["FP"],
                               FPR=None if name.startswith("eval") else 100 * P["FP"] / P["NB"],
                               precision=None if name.startswith("eval") else P["TP"] / max(1, P["TP"] + P["FP"]))
# true positives lost or delayed by the heuristic layer (deployed full list vs sustained only)
lost = []
for f in F:
    for k, r in D[f]["malware"].items():
        a0 = r["alert"]["noheur"]; a1 = decide(r, FULL, "extfull")
        if a0 and not a1: lost.append(dict(family=f, key=k, comm=dec_comm(r) or r["first_comm"], reason="never alerted"))
        elif a0 and a1 and a1["chunk"] > a0["chunk"]:
            lost.append(dict(family=f, key=k, delay_chunks=a1["chunk"] - a0["chunk"], extra_kb=(a1["wbytes"] - a0["wbytes"]) / 1024))
out["tp_affected_by_heuristics_full"] = lost
json.dump(out, open(outp, "w"), indent=1)
for name in out["pooled"]: print(name, json.dumps(out["pooled"][name]))
print("gates", json.dumps(out["gates"]))
print("TP lost/delayed:", len([x for x in lost if x.get("reason")]), "/", len([x for x in lost if not x.get("reason")]))
