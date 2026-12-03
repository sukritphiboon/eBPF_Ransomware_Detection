"""Task A (MBD3 part): re-run eval-only inference per LOFO fold ONCE, keep per-chunk probability and cumulative
WRITE bytes for every malware process, and derive MBD3/TP/FN at many thresholds (and 'sustained 3 chunks').
Mirrors ML_Pipeline/evaluation/export_per_process_mbd3.export_family + lofo_pipeline._compute_mdr_mbd3 exactly
(same dataset, same checkpoint <Family>_best.pth, same chunking); nothing in the original folders is modified.
Validation gate: first-crossing results at 0.30 must equal the stored per_process_mbd3_<Family>.json.
Usage: python task_a_mbd3_rerun.py <Family>
"""
import os, sys, json, time, builtins
try:
    import resource                      # Unix only
    def _rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
except ImportError:                      # Windows
    def _rss(): return -1
_open = builtins.open
open = lambda p, m="r": _open(p, m, encoding="utf-8")   # Windows (cp874) safe
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))
from lofo_pipeline import (Config, Clear_uLSTM, ProcessLevelDataset, discover_files, _family_in_path, MODEL_WRITE_OPCODE)
LOFO = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
OUT = ROOT / "results" / "revision_r1" / "mbd3"; OUT.mkdir(exist_ok=True)
THS = [round(0.05 * i, 2) for i in range(2, 20)]; SUS = 3
fam = sys.argv[1]; t0 = time.time()
MAXP = int(os.environ.get("MAXP", "0"))   # smoke test: stop after MAXP malware processes (gate then compares the first MAXP only)
cfg = Config(); dev = torch.device("cpu")
files = [f for f in discover_files(ROOT / "dataset_final_for_ai", cfg) if _family_in_path(f, fam)]
ds = ProcessLevelDataset(files, cfg, benign_cap=0, downsample_events=False, seed=cfg.seed + 2, store_sizes=True,
                         desc_prefix=f"{fam} test ", cache_dir=None)
model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers)
ck = torch.load(LOFO / "ckpt" / f"{fam}_best.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ck.get("model_state", ck)); model.eval()
print(f"[{fam}] dataset ready {time.time()-t0:.0f}s, procs={len(ds)}, rss={_rss()}MB", flush=True)

procs = []   # per malware process: (meta, probs[], cum_write_bytes[])
with torch.no_grad():
    for i in range(len(ds)):
        tokens, sizes_arr, opcodes_arr, label = ds[i]
        if label.item() == 0.0: continue
        tok = tokens.unsqueeze(0).to(dev); hidden = None; cum = 0; ev = 0; P = []; C = []
        for start in range(0, tok.shape[1], cfg.chunk_size * 2):
            chunk = tok[:, start:start + cfg.chunk_size * 2]
            if chunk.shape[1] == 0: break
            n_ev = chunk.shape[1] // 2
            logits, hidden = model(chunk, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach()) if cfg.stateful_hidden else None
            P.append(torch.sigmoid(logits).item())
            end = min(ev + n_ev, len(sizes_arr))
            cum += int(np.sum(sizes_arr[ev:end][opcodes_arr[ev:end] == MODEL_WRITE_OPCODE])); ev = end
            C.append(cum)
        procs.append((list(ds.metadata[i]), np.array(P), np.array(C, dtype=np.int64)))
        if MAXP and len(procs) >= MAXP: break
print(f"[{fam}] inference done {time.time()-t0:.0f}s, malware procs={len(procs)}, rss={_rss()}MB", flush=True)

def first_cross(P, t):
    k = np.flatnonzero(P >= t); return int(k[0]) if len(k) else None
def sustained(P, t, m=SUS):
    ok = P >= t
    if len(ok) < m: return None
    run = np.convolve(ok.astype(int), np.ones(m, dtype=int), mode="valid") == m   # run[j]: chunks j..j+m-1 all >= t
    k = np.flatnonzero(run); return int(k[0] + m - 1) if len(k) else None   # alert at the m-th chunk
res = {"family": fam, "n_malware_procs": len(procs), "metadata": [p[0] for p in procs], "by_threshold": {}}
for t in THS:
    row = {}
    for name, fn in (("first_cross", first_cross), ("sustained3", sustained)):
        kb = []
        for _, P, C in procs:
            k = fn(P, t); kb.append(None if k is None else round(float(C[k]) / 1024.0, 3))
        det = [x for x in kb if x is not None]
        row[name] = {"TP": len(det), "FN": len(kb) - len(det), "p75_kb": (round(float(np.percentile(det, 75)), 1) if det else None), "per_process_kb": kb}
    res["by_threshold"][str(t)] = row
# validation gate vs stored 0.30 export
from collections import defaultdict
sj = json.load(open(LOFO / f"per_process_mbd3_{fam}.json"))
new30 = res["by_threshold"]["0.3"]["first_cross"]["per_process_kb"]
st, nw = defaultdict(list), defaultdict(list)   # process order inside the dataset is not stable -> align on (file, pid)
for m, v in zip(sj["per_process_mbd3_metadata"], sj["per_process_mbd3_kb"]): st[tuple(m)].append(-1.0 if v is None else v)
for m, v in zip(res["metadata"], new30): nw[tuple(m)].append(-1.0 if v is None else v)
if MAXP:
    same = all(all(any(abs(a - b) < 0.5 for b in st[k]) for a in nw[k]) for k in nw)
else:
    same = set(nw) == set(st) and all(len(nw[k]) == len(st[k]) and all(abs(a - b) < 0.5 for a, b in zip(sorted(nw[k]), sorted(st[k]))) for k in nw)
res["gate_matches_stored_0.30"] = bool(same)
# second gate: TP/FN at each threshold must equal per-process (max prob >= t) from the saved lofo_merged probs
d = json.load(open(LOFO / f"{fam}.json")); L = np.array(d["labels"]); Pm = np.array(d["probs"])
res["gate_tpfn_vs_saved_probs"] = None if MAXP else {str(t): [int((Pm[L == 1] >= t).sum()), res["by_threshold"][str(t)]["first_cross"]["TP"]] for t in (0.3, 0.85)}
json.dump(res, open(OUT / (f"SMOKE_mbd3_multi_{fam}.json" if MAXP else f"mbd3_multi_{fam}.json"), "w"))
print(f"[{fam}] gate_matches_stored_0.30={same}; TP saved-vs-new {res['gate_tpfn_vs_saved_probs']}; total {time.time()-t0:.0f}s, rss={_rss()}MB")
