"""Detection under simulated kernel event loss (revision R1, follow-up to Task C).

For one LOFO family: re-run the family's held-out checkpoint (<Family>_best.pth) over every
malware process, after dropping events BEFORE tokenisation, as the deployed sensor would lose
them when the ring buffer is full.  The deployed tokenizer recomputes WaR/RaR and inter-event
times from the events it actually sees, so dropping before tokenisation reproduces that.

Variants: drop rate p in RATES, pattern in {iid, burst}, seeds 0..S-1.  p = 0 is the
validation gate (must reproduce Task A: per-family TP/FN and first-cross MBD3 at 0.30).
  iid   : each event dropped independently with probability p.
  burst : time is cut into 100 ms slots; each slot is dropped with probability p (all events of
          that slot are lost), mimicking full-buffer periods.  Slot decisions depend only on the
          run file, slot index and seed, so all processes of a run share the same lost slots.
Damage accounting: bytes written by the process count even when the sensor did not see them
(the sensor's blindness does not undo the writes).  MBD-at-detection = real cumulative WRITE
bytes up to the last event of the detecting chunk.
Usage: python replay_loss.py <Family> <data_root> <ckpt_dir> <out_dir>
"""
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PROJ_ROOT", HERE.parents[2]))
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))
sys.path.insert(0, str(ROOT / "inference"))
import lofo_pipeline as LP
from tokenizer import remap_opcode

fam, data_root, ckpt_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
RATES = [float(x) for x in os.environ.get("RATES", "0,0.10,0.17,0.30,0.56").split(",")]
PATTERNS = os.environ.get("PATTERNS", "iid,burst").split(",")
SEEDS = int(os.environ.get("SEEDS", "3"))
SLOT_S = 0.1
THR, SUS = 0.30, 3
MAXP = int(os.environ.get("MAXP", "0"))
os.makedirs(out_dir, exist_ok=True)

_orig_tok = LP.tokenize_parquet_for_pid
STATE = {"p": 0.0, "pattern": "iid", "seed": 0}
WRITE = LP.MODEL_WRITE_OPCODE


def _slot_keep(ts, key, p, seed):
    slots = np.floor(ts / SLOT_S).astype(np.int64)
    h = int(hashlib.sha256(("%s|%d" % (key, seed)).encode()).hexdigest()[:8], 16)
    u = np.random.default_rng(h).random(int(slots.max()) + 1 if len(slots) else 1)
    return u[slots] >= p


def tok_with_loss(df):
    # benign processes are not evaluated here: skip them cheaply (empty -> filtered out)
    if df["Label"].max() <= 0:
        return (np.empty(0, np.int32), np.empty(0, np.int64), np.empty(0, np.int8))
    # lofo_pipeline already sorted this group by Timestamp before calling the tokenizer, and the
    # tokenizer sorts again; no extra copy here.
    p = STATE["p"]
    raw_op = df["OpCode"].to_numpy()
    is_w = np.where(raw_op == 2, 0, raw_op) == WRITE        # remap_opcode: sensor READ=2 -> 0, others unchanged
    wbytes = np.where(is_w, df["Size (Bytes)"].to_numpy(dtype=np.int64), 0)
    if p <= 0:
        keep = np.ones(len(df), bool)
    elif STATE["pattern"] == "iid":
        pid = int(df["Process ID"].iloc[0])
        rng = np.random.default_rng([STATE["seed"], pid, len(df)])
        keep = rng.random(len(df)) >= p
    else:
        keep = _slot_keep(df["Timestamp"].to_numpy(dtype=np.float64), STATE["run_key"], p, STATE["seed"])
    kept = df if keep.all() else df[keep]
    if len(kept) == 0:
        return (np.empty(0, np.int32), np.empty(0, np.int64), np.empty(0, np.int8))
    tokens, _sizes, _ops = _orig_tok(kept)
    # real write bytes between consecutive kept events (dropped writes included)
    cum = np.cumsum(wbytes)
    idx = np.flatnonzero(keep)
    real_cum_at_kept = cum[idx]
    gaps = np.diff(np.concatenate(([0], real_cum_at_kept)))
    return tokens, gaps.astype(np.int64), np.full(len(gaps), WRITE, np.int8)


LP.tokenize_parquet_for_pid = tok_with_loss

# Every malware file is named recording_filtered.parquet, so the dataset's metadata
# (basename, pid) is not unique across runs.  Give lofo_pipeline a basename() that keeps the
# run folder for that file name only; nothing else in the module depends on the exact value.
class _PathProxy:
    def __getattr__(self, n): return getattr(os.path, n)
    def basename(self, p):
        b = os.path.basename(p)
        return os.path.basename(os.path.dirname(p)) + "/" + b if b == "recording_filtered.parquet" else b
class _OsProxy:
    path = _PathProxy()
    def __getattr__(self, n): return getattr(os, n)
LP.os = _OsProxy()

# run_key for burst slots: patch _tokenize_file_cached to know which file is being read
_orig_tfc = LP._tokenize_file_cached
def _tfc(fp, *a, **k):
    STATE["run_key"] = os.path.basename(os.path.dirname(fp))
    return _orig_tfc(fp, *a, **k)
LP._tokenize_file_cached = _tfc

# Read only the rows of malware processes (any Label > 0, the same rule the dataset uses).
# Benign processes are not evaluated here and their rows made single large run files exceed RAM.
import pandas as _pd
import pyarrow as _pa, pyarrow.compute as _pc, pyarrow.parquet as _pq
def _read_mw(fp, columns, pids):
    # Same rows and columns as lofo_pipeline._read_parquet_by_pids, restricted to malware processes,
    # with "Path Name" dictionary-encoded (pandas Categorical).  The tokenizer only uses paths as
    # equality keys, so values are unchanged; memory falls enough for BlackBasta's largest
    # process (19.7 M events), which did not fit in 7.8 GB as per-row Python strings.
    lab = _pd.read_parquet(fp, columns=["Process ID", "Label"])
    mw = sorted(int(x) for x in lab.loc[lab["Label"] > 0, "Process ID"].unique().tolist())
    del lab
    want = [p for p in pids if int(p) in set(mw)]
    if not want:
        return {}
    pf = _pq.ParquetFile(fp)
    parts = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=columns)
        t = t.filter(_pc.is_in(t["Process ID"], value_set=_pa.array(want, type=t.schema.field("Process ID").type)))
        if t.num_rows:
            parts.append(t)
    if not parts:
        return {}
    t = _pa.concat_tables(parts)
    del parts
    if "Path Name" in t.column_names:
        i = t.column_names.index("Path Name")
        t = t.set_column(i, "Path Name", _pc.dictionary_encode(t.column("Path Name")))
    df = t.to_pandas()
    del t
    # narrower integer types (values unchanged) to keep the 19.7 M-event BlackBasta process in RAM
    for c, dt in (("OpCode", "int8"), ("Label", "int8"), ("Process ID", "int32")):
        if c in df.columns:
            df[c] = df[c].astype(dt)
    out = {int(pid): g for pid, g in df.groupby("Process ID", sort=False)}
    del df
    return out
LP._read_parquet_by_pids = _read_mw

cfg = LP.Config()
files = [f for f in LP.discover_files(data_root, cfg) if LP._family_in_path(f, fam)]
MAXF = int(os.environ.get("MAXF", "0"))   # smoke test: only the first MAXF run files
if MAXF:
    files = files[:MAXF]
model = LP.Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers)
ck = torch.load(Path(ckpt_dir) / f"{fam}_best.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ck.get("model_state", ck)); model.eval()
torch.set_num_threads(1)


def evaluate():
    # one run file at a time: keeps memory to a single file's processes (the whole-family dataset
    # did not fit in 7.8 GB for Akira/BlackBasta); per-process results are identical.
    res = {}
    n = 0
    for fp in files:
        ds = LP.ProcessLevelDataset([fp], cfg, benign_cap=0, downsample_events=False, seed=cfg.seed + 2,
                                    store_sizes=True, desc_prefix=f"{fam} ", cache_dir=None)
        n = _eval_ds(ds, res, n)
        del ds
        if MAXP and n >= MAXP: break
    return res, n


def _eval_ds(ds, res, n):
    with torch.no_grad():
        for i in range(len(ds)):
            tokens, sizes, ops, label = ds[i]
            if label.item() == 0.0:
                continue
            key = "%s|%s" % (ds.metadata[i][0], ds.metadata[i][1])
            run = None
            tok = tokens.unsqueeze(0); hidden = None; ev = 0; cum = 0; P = []; C = []
            for s in range(0, tok.shape[1], cfg.chunk_size * 2):
                ch = tok[:, s:s + cfg.chunk_size * 2]
                if ch.shape[1] == 0: break
                ne = ch.shape[1] // 2
                lg, hidden = model(ch, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach()) if cfg.stateful_hidden else None
                P.append(torch.sigmoid(lg).item())
                e = min(ev + ne, len(sizes)); cum += int(np.sum(np.asarray(sizes[ev:e]))); ev = e; C.append(cum)
            P = np.array(P); C = np.array(C)
            ok = P >= THR
            fc = int(np.flatnonzero(ok)[0]) if ok.any() else None
            sus = None
            if len(ok) >= SUS:
                r = np.flatnonzero(np.convolve(ok.astype(int), np.ones(SUS, int), "valid") == SUS)
                sus = int(r[0]) + SUS - 1 if len(r) else None
            assert key not in res, "duplicate process key " + key
            res[key] = ({"n_chunks": len(P), "n_events_seen": int(len(sizes)),
                "fc_chunk": fc, "fc_bytes": int(C[fc]) if fc is not None else None,
                "sus_chunk": sus, "sus_bytes": int(C[sus]) if sus is not None else None,
                "max_prob": float(P.max()) if len(P) else None})
            n += 1
            if MAXP and n >= MAXP: break
    return n


t0 = time.time()
out = {"family": fam, "rates": RATES, "patterns": PATTERNS, "seeds": SEEDS, "slot_s": SLOT_S,
       "threshold": THR, "sustained": SUS, "variants": {}}
OUTF = os.path.join(out_dir, "replay_loss_%s.json" % fam)
if os.path.exists(OUTF):          # resume: keep variants already computed (possibly from a larger design)
    prev = json.load(open(OUTF))
    out["variants"] = prev.get("variants", {})
    print("[%s] resume: %d variants already present" % (fam, len(out["variants"])), flush=True)
for p in RATES:
    for pat in (["none"] if p == 0 else PATTERNS):
        for sd in (range(1) if p == 0 else range(SEEDS)):
            vk = "p%.2f_%s_s%d" % (p, pat, sd)
            if vk in out["variants"]:
                continue
            STATE.update(p=p, pattern=pat, seed=sd)
            r, nds = evaluate()
            out["variants"][vk] = r
            ndet = sum(1 for x in r.values() if x["fc_chunk"] is not None)
            ntot = len(r)
            print("[%s] %s procs=%d detected=%d elapsed=%.0fs" % (fam, vk, ntot, ndet, time.time() - t0), flush=True)
            json.dump(out, open(OUTF + ".tmp", "w")); os.replace(OUTF + ".tmp", OUTF)
print("[%s] done %.0fs" % (fam, time.time() - t0), flush=True)
