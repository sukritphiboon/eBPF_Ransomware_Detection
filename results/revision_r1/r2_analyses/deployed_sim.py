"""Deployed decision rule under LOFO (revision R2.2 / R1.4 / R3.7).

For each held-out family, run its LOFO checkpoint (<Family>_best.pth) chunk by chunk over
  (a) every malware process (515 in total; keys from replay_loss p0.00 = LOFO evaluation), and
  (b) every benign test process whose stored LOFO max probability is >= 0.85 (only these can
      satisfy the deployed rule; benign processes below 0.85 can never alert).
The deployed rule (inference/trace_dashboard.py): after each full 100-event chunk, if
prob >= 0.85 for >= 3 consecutive chunks, call HeuristicChecker.check(pid, comm, prob,
paths_written, write_bytes_total); alert when it returns True, otherwise keep going (the check
is repeated on later qualifying chunks).  paths_written = first 1000 distinct WRITE paths;
comm = Process Name of the event that completes the chunk (as in the dashboard).
Rule 1b (/proc/<pid>/exe under a system prefix) cannot be evaluated offline and is treated as
not firing (pid=-1).  Tokenisation mirrors batch_tokenizer.tokenize_parquet_for_pid event by
event (same tokenize_event, same Timestamp sort), so processing can stop once every variant
has alerted.  Heuristic variants: trusted flag in {0,1} (whether comm is in the trusted list;
the list itself is applied afterwards for each list variant) x extension list in {full, without
the held-out family's own extensions}.
Usage: python deployed_sim.py <Family> <data_root> <benign_dir> <ckpt_dir> <benign_fp_list.json> <replay_out_dir> <out_dir>
"""
import os, sys, json, time, glob
from pathlib import Path
import numpy as np, torch, pandas as pd
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
ROOT = Path(os.environ["PROJ_ROOT"])
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training")); sys.path.insert(0, str(ROOT / "inference"))
import lofo_pipeline as LP
from tokenizer import tokenize_event, remap_opcode
import heuristics as H

fam, data_root, benign_dir, ckpt_dir, fp_list, rdir, out_dir = sys.argv[1:8]
os.makedirs(out_dir, exist_ok=True)
CH = 100; THR_DEP = 0.85; SUS = 3; THR_EVAL = 0.30
FULL_EXT = set(H.RANSOM_EXTENSIONS)
FAM_EXT = {"HelloKitty": {".tmp_", ".README_TO_RESTORE"}, "Sodinokibi": {".vemar"}, "Monti": {".monti"}}
EXT_VARIANTS = {"extfull": FULL_EXT, "extxfam": FULL_EXT - FAM_EXT.get(fam, set())}
COLS = ["Timestamp", "Process ID", "OpCode", "Size (Bytes)", "Offset (Bytes)", "Path Name", "Process Name", "Label"]

cfg = LP.Config()
model = LP.Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers)
ck = torch.load(Path(ckpt_dir) / f"{fam}_best.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ck.get("model_state", ck)); model.eval(); torch.set_num_threads(1)
checker = H.HeuristicChecker()

def heur_mod(trusted, extset, paths, wbytes, comm):
    """score modifier of HeuristicChecker.check (prob=0 never alerts -> adjusted score = modifier)."""
    H.TRUSTED_PROCESSES = {comm.lower().strip()} if trusted else set()
    H.RANSOM_EXTENSIONS = extset
    ok, reasons = checker.check(-1, comm, 0.0, paths, wbytes)
    assert not ok
    adj = [r for r in reasons if r.startswith("suppressed:adjusted_score=")][0]
    return round(float(adj.split("=")[1]), 2), [r for r in reasons if not r.startswith("suppressed")]

def read_pids(fp, pids):
    pf = pq.ParquetFile(fp)
    va = pa.array(sorted(set(pids)), type=pf.schema_arrow.field("Process ID").type)
    parts = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=COLS)
        t = t.filter(pc.is_in(t["Process ID"], value_set=va))
        if t.num_rows: parts.append(t)
    if not parts: return {}
    t = pa.concat_tables(parts)
    for c in ("Path Name", "Process Name"):
        i = t.column_names.index(c); t = t.set_column(i, c, pc.dictionary_encode(t.column(c)))
    df = t.to_pandas(); del t
    return {int(p): g for p, g in df.groupby("Process ID", sort=False)}

def simulate(df, stop_early, need_fc_chunk=None):
    d = df.sort_values("Timestamp").reset_index(drop=True)      # same sort as batch_tokenizer
    ts = d["Timestamp"].to_numpy(np.float64); op = d["OpCode"].to_numpy(np.int64)
    sz = d["Size (Bytes)"].to_numpy(np.int64); off = d["Offset (Bytes)"].to_numpy(np.int64)
    # missing values become the string "nan", as pandas astype(str) does on the plain object
    # column that lofo_pipeline passes to batch_tokenizer
    path = np.array([x if isinstance(x, str) else "nan" for x in d["Path Name"].astype(object)], dtype=object)
    comm = np.array([x if isinstance(x, str) else "nan" for x in d["Process Name"].astype(object)], dtype=object)
    n = len(d); lrm = {}; prev = float(ts[0]); hidden = None
    paths = set(); wb = 0; cons = 0; buf = []
    V = [(t, e) for t in (0, 1) for e in EXT_VARIANTS]
    alert = {f"tr{t}_{e}": None for t, e in V}; alert["noheur"] = None
    fc = None; maxp = 0.0; nfull = 0; cache = {}; probs = []
    for i in range(n):
        mop = remap_opcode(int(op[i]))
        if int(op[i]) == 1:
            wb += int(sz[i])
            if len(paths) < 1000: paths.add(path[i])
        t1, t2 = tokenize_event(float(ts[i]), mop, int(sz[i]), int(off[i]), prev, path[i], lrm)
        buf += [t1, t2]; prev = float(ts[i])
        last = i == n - 1
        if len(buf) >= 2 * CH or (last and buf):
            full = len(buf) >= 2 * CH
            with torch.no_grad():
                lg, hidden = model(torch.tensor([buf], dtype=torch.long), hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
            p = torch.sigmoid(lg).item(); buf = []; probs.append(p)
            c = len(probs) - 1; maxp = max(maxp, p)
            if fc is None and p >= THR_EVAL: fc = dict(chunk=c, wbytes=wb)
            if not full: break              # deployed pipeline never scores a partial chunk
            nfull += 1
            cons = cons + 1 if p >= THR_DEP else 0
            if cons >= SUS:
                if alert["noheur"] is None: alert["noheur"] = dict(chunk=c, wbytes=wb, prob=p)
                key = (len(paths), wb > 10 * 1024 * 1024, comm[i])
                for t, e in V:
                    k = f"tr{t}_{e}"
                    if alert[k] is not None: continue
                    ck_ = (t, e) + key
                    if ck_ not in cache: cache[ck_] = heur_mod(t, EXT_VARIANTS[e], paths, wb, comm[i])
                    mod, rs = cache[ck_]
                    if p + mod >= 0.85 - 1e-9:
                        alert[k] = dict(chunk=c, wbytes=wb, prob=p, mod=mod, reasons=rs, comm=comm[i])
            if stop_early and all(v is not None for v in alert.values()) and fc is not None:
                break
    comms = sorted(set(comm.tolist())) if len(set(comm.tolist())) <= 5 else sorted(set(comm.tolist()))[:5]
    return dict(n_events=n, n_chunks_scored=len(probs), max_prob_seen=maxp, fc=fc, alert=alert, comms=comms,
                first_comm=comm[0], ran_to_end=len(probs) == (n + CH - 1) // CH)

t0 = time.time(); OUT = os.path.join(out_dir, f"deployed_{fam}.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {"family": fam, "malware": {}, "benign": {}}
# ---- benign (stored max >= 0.85) ----
fpl = [x for x in json.load(open(fp_list))[fam] if x[2] >= 0.85]
if not res.get("benign_done"):
    res["benign"] = {}
    sep = [x for x in fpl if x[0] != "recording_filtered.parquet"]
    inrun = [x for x in fpl if x[0] == "recording_filtered.parquet"]
    for base, pid, sp in sep:
        g = read_pids(os.path.join(benign_dir, base), [pid])
        r = simulate(g[pid], stop_early=False)
        r.update(stored_prob=sp, file=base, gate=abs(r["max_prob_seen"] - sp) < 1e-4)
        res["benign"][f"{base}|{pid}"] = r
    # label-0 processes inside held-out malware runs: the stored metadata has no run folder, so
    # every run of the family holding that pid (all rows Label 0) is scored and matched on max prob
    want = {pid: sp for _, pid, sp in inrun}
    found = {pid: [] for pid in want}
    for fp in sorted(glob.glob(os.path.join(data_root, fam, "*", "recording_filtered.parquet"))):
        g = read_pids(fp, list(want))
        for pid, df in g.items():
            if df["Label"].max() > 0: continue
            r = simulate(df, stop_early=False)
            r.update(stored_prob=want[pid], file=os.path.relpath(fp, data_root))
            found[pid].append(r)
        del g
    for pid, rs in found.items():
        m = [r for r in rs if abs(r["max_prob_seen"] - want[pid]) < 1e-4]
        if len(m) >= 1:
            r = m[0]; r.update(gate=True, n_candidates=len(rs), n_matching=len(m))
        else:
            r = dict(gate=False, stored_prob=want[pid], n_candidates=len(rs),
                     candidates_max=[x["max_prob_seen"] for x in rs])
        res["benign"][f"recording_filtered.parquet|{pid}"] = r
    res["benign_done"] = True
    json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
print(f"[{fam}] benign done {len(fpl)} in {time.time()-t0:.0f}s", flush=True)
# ---- malware ----
rep = json.load(open(os.path.join(rdir, f"replay_loss_{fam}.json")))["variants"]["p0.00_none_s0"]
byrun = {}
for k, r in rep.items():
    if k in res["malware"]: continue
    byrun.setdefault(k.split("/")[0], []).append((int(k.split("|")[1]), k, r))
for run, items in sorted(byrun.items()):
    g = read_pids(os.path.join(data_root, fam, run, "recording_filtered.parquet"), [p for p, _, _ in items])
    for pid, k, rr in items:
        r = simulate(g[pid], stop_early=True)
        r["gate_fc_chunk"] = (r["fc"]["chunk"] if r["fc"] else None) == rr["fc_chunk"]
        r["replay_fc_chunk"] = rr["fc_chunk"]; r["replay_max_prob"] = rr["max_prob"]
        res["malware"][k] = r
    del g
    json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
    print(f"[{fam}] {run} {len(items)} {time.time()-t0:.0f}s", flush=True)
print(f"[{fam}] done {time.time()-t0:.0f}s", flush=True)
