"""Streaming per-process feature extraction (memory-safe) for the Task B baselines.

Reproduces ML_Pipeline/evaluation/baseline_learned.proc_features (22 features) EXACTLY, and adds
token-derived aggregates computed from the same quantisation the uLSTM tokenizer uses
(inference/tokenizer.py): size_q, delta_t_q, 4 KB-page offset (6 bits), rename/WaR/RaR aux bits.
Reads one parquet row group at a time (the original loads whole files and is killed on 3 GB RAM).
Assumes rows are time-ordered inside each Process ID (checked by validate_against_original()).
"""
import os, sys, math
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'ML_Pipeline', 'evaluation'))
import baseline_learned as bl   # reuse constants so nothing can drift

COLS = bl.COLS
WRITE_OP, READ_OP, RENAME_OP, MIN_EVENTS = bl.WRITE_OP, bl.READ_OP, bl.RENAME_OP, bl.MIN_EVENTS
USER_P, SYS_P = tuple(bl.USER_DATA_PATHS), tuple(bl.SYSTEM_PATHS)

PATH_EXT = ["n_unique_paths", "n_unique_ext", "ext_diversity", "mean_path_depth", "max_ext_len",
            "frac_writes_user_data", "frac_writes_system"]
V0_OLD22 = list(bl.FEATURE_NAMES)
V1_NO_PATH15 = [f for f in V0_OLD22 if f not in PATH_EXT]
V2_TOKEN16 = ["write_ratio", "read_ratio", "rename_ratio", "log_total_events", "war_rate", "rar_rate",
              "size_q_mean_w", "size_q_std_w", "size_q_max_w", "log_write_bytes_q",
              "dt_q_mean", "dt_q_std", "log_duration_q",
              "off_tok_mean_w", "off_tok_std_w", "off_tok_zero_frac_w"]
VARIANTS = {"V0_old22": V0_OLD22, "V1_no_path15": V1_NO_PATH15, "V2_token16": V2_TOKEN16}


def _chan(c1, m1, M1, c2, m2, M2):
    """Merge (count, mean, M2) accumulators (Chan et al.)."""
    if c2 == 0: return c1, m1, M1
    if c1 == 0: return c2, m2, M2
    c = c1 + c2; d = m2 - m1
    return c, m1 + d * c2 / c, M1 + M2 + d * d * c1 * c2 / c


class Acc:
    def __init__(self):
        self.n = self.nw = self.nr = self.nren = 0
        self.war = self.rar = 0.0
        self.label = 0
        self.w = (0, 0.0, 0.0); self.wsum = 0.0; self.wmax = 0.0       # raw write size
        self.dt = (0, 0.0, 0.0)                                       # raw inter-event dt (n-1 diffs)
        self.t_first = None; self.t_last = None
        self.paths = set(); self.depth_sum = 0.0
        self.n_user_w = self.n_sys_w = self.n_off0_w = 0
        self.wq = (0, 0.0, 0.0); self.wqmax = 0.0; self.wqbytes = 0.0  # token size_q on writes
        self.dq = (0, 0.0, 0.0); self.dq_ms = 0.0                      # token delta_t_q on all events
        self.ot = (0, 0.0, 0.0); self.ot_zero = 0                      # token offset (page & 63) on writes


def _stats(x):
    c = len(x)
    if c == 0: return 0, 0.0, 0.0
    m = float(x.mean()); return c, m, float(((x - m) ** 2).sum())


def _update(acc, g):
    o, s, of, t, war, rar, lab, depth, isu, iss, codes, dobj = g
    n = len(o)
    first = acc.t_first is None
    prev = np.empty(n); prev[0] = t[0] if first else acc.t_last; prev[1:] = t[:-1]
    lapse = t - prev                                  # first event of a process: 0 (as in tokenizer)
    acc.n += n
    w = o == WRITE_OP; nw = int(w.sum())
    acc.nw += nw; acc.nr += int((o == READ_OP).sum()); acc.nren += int((o == RENAME_OP).sum())
    acc.war += float(war.sum()); acc.rar += float(rar.sum()); acc.label = max(acc.label, int(lab.max()))
    if first: acc.t_first = float(t[0])
    acc.t_last = float(t[-1])
    raw_dt = lapse[1:] if first else lapse
    acc.dt = _chan(*acc.dt, *_stats(raw_dt))
    dq = np.minimum(np.floor(np.log2(np.maximum(lapse, 0.0) * 1000.0 + 1.0)), 15)
    acc.dq = _chan(*acc.dq, *_stats(dq)); acc.dq_ms += float((2.0 ** dq - 1.0).sum())
    u = np.unique(codes)
    acc.paths.update(dobj[u].tolist())
    acc.depth_sum += float(depth.sum())
    if nw:
        ws = s[w]
        acc.w = _chan(*acc.w, *_stats(ws)); acc.wsum += float(ws.sum()); acc.wmax = max(acc.wmax, float(ws.max()))
        acc.n_user_w += int(isu[w].sum()); acc.n_sys_w += int(iss[w].sum()); acc.n_off0_w += int((of[w] == 0).sum())
        wq = np.minimum(np.floor(np.log2(ws + 1.0)), 15)
        acc.wq = _chan(*acc.wq, *_stats(wq)); acc.wqmax = max(acc.wqmax, float(wq.max())); acc.wqbytes += float((2.0 ** wq).sum())
        ot = (np.floor(of[w] / 4096).astype(np.int64) & 63).astype(np.float64)
        acc.ot = _chan(*acc.ot, *_stats(ot)); acc.ot_zero += int((ot == 0).sum())


def _finalize(a):
    n = a.n; nw = a.nw
    exts = [os.path.splitext(p)[1] for p in a.paths]
    nzx = [e for e in exts if e]
    nup, nux = len(a.paths), len(set(nzx))
    dur = a.t_last - a.t_first
    sd = lambda acc: math.sqrt(acc[2] / acc[0]) if acc[0] > 0 else 0.0
    f = {
        "write_ratio": nw / n, "read_ratio": a.nr / n, "rename_ratio": a.nren / n,
        "log_total_events": math.log1p(n),
        "log_total_write_bytes": math.log1p(a.wsum if nw else 0.0),
        "mean_write_size": a.w[1] if nw else 0.0, "max_write_size": a.wmax if nw else 0.0,
        "std_write_size": sd(a.w) if nw > 1 else 0.0,
        "mean_inter_event_dt": a.dt[1], "std_inter_event_dt": sd(a.dt),
        "duration_s": dur, "events_per_s": (n / dur if dur > 0 else float(n)),
        "n_unique_paths": float(nup), "n_unique_ext": float(nux),
        "ext_diversity": (nux / nup if nup else 0.0),
        "mean_path_depth": a.depth_sum / n, "max_ext_len": float(max((len(e) for e in exts), default=0)),
        "frac_writes_user_data": (a.n_user_w / nw if nw else 0.0), "frac_writes_system": (a.n_sys_w / nw if nw else 0.0),
        "war_rate": a.war / n, "rar_rate": a.rar / n,
        "frac_inplace_writes": (a.n_off0_w / nw if nw else 0.0),
        # token-derived aggregates (quantised exactly like inference/tokenizer.py)
        "size_q_mean_w": a.wq[1] if nw else 0.0, "size_q_std_w": sd(a.wq) if nw > 1 else 0.0,
        "size_q_max_w": a.wqmax if nw else 0.0, "log_write_bytes_q": math.log1p(a.wqbytes if nw else 0.0),
        "dt_q_mean": a.dq[1], "dt_q_std": sd(a.dq), "log_duration_q": math.log1p(a.dq_ms),
        "off_tok_mean_w": a.ot[1] if nw else 0.0, "off_tok_std_w": sd(a.ot) if nw > 1 else 0.0,
        "off_tok_zero_frac_w": (a.ot_zero / nw if nw else 0.0),
        "label": a.label, "n": n,
    }
    return f


def _prep_chunk(tb):
    col = tb['Path Name'].combine_chunks()
    if not pa.types.is_dictionary(col.type):
        col = col.dictionary_encode()
    dstr = col.dictionary
    codes = col.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
    dlist = dstr.to_pylist()
    if (codes < 0).any():                       # original: fillna("")
        if "" in dlist: e = dlist.index("")
        else: dlist.append(""); e = len(dlist) - 1
        codes = np.where(codes < 0, e, codes)
    dstr = pa.array(dlist, type=pa.string())
    depth_d = pc.count_substring(dstr, "/").to_numpy(zero_copy_only=False).astype(np.float64)
    isu_d = np.zeros(len(dlist), bool); iss_d = np.zeros(len(dlist), bool)
    for p in USER_P: isu_d |= pc.starts_with(dstr, pattern=p).to_numpy(zero_copy_only=False)
    for p in SYS_P: iss_d |= pc.starts_with(dstr, pattern=p).to_numpy(zero_copy_only=False)
    dobj = np.array(dlist, dtype=object)
    return codes, depth_d, isu_d, iss_d, dobj


def extract_file(path, pids=None, malware=False):
    """Per-process feature dicts for one parquet.  malware=True -> pids = all Label==1 pids, keep label==1.
    Otherwise pids = explicit set (benign selection), keep label==0."""
    pf = pq.ParquetFile(path, read_dictionary=['Path Name'])
    ng = pf.metadata.num_row_groups
    if malware:
        s = set()
        for i in range(ng):
            tb = pf.read_row_group(i, columns=['Process ID', 'Label'])
            s.update(pc.unique(pc.filter(tb['Process ID'], pc.equal(tb['Label'], 1))).to_pylist())
        pids = s
    if not pids:
        return []
    vs = pa.array(sorted(pids), type=pa.int64())
    accs = {}
    for i in range(ng):
        tb = pf.read_row_group(i, columns=COLS)
        tb = tb.filter(pc.is_in(tb['Process ID'].cast(pa.int64()), value_set=vs))
        if tb.num_rows == 0: continue
        codes, depth_d, isu_d, iss_d, dobj = _prep_chunk(tb)
        pid = tb['Process ID'].to_numpy(zero_copy_only=False).astype(np.int64)
        o = tb['OpCode'].to_numpy(zero_copy_only=False); s_ = tb['Size (Bytes)'].to_numpy(zero_copy_only=False).astype(np.float64)
        of = tb['Offset (Bytes)'].to_numpy(zero_copy_only=False).astype(np.float64)
        t = tb['Timestamp'].to_numpy(zero_copy_only=False).astype(np.float64)
        lab = tb['Label'].fill_null(0).to_numpy(zero_copy_only=False)
        war = tb['WaR_overlap'].fill_null(0).to_numpy(zero_copy_only=False).astype(np.float64)
        rar = tb['RaR_overlap'].fill_null(0).to_numpy(zero_copy_only=False).astype(np.float64)
        order = np.argsort(pid, kind='stable'); ps = pid[order]
        cuts = np.flatnonzero(np.diff(ps)) + 1
        for seg in np.split(order, cuts):
            p = int(pid[seg[0]]); a = accs.get(p)
            if a is None: a = accs[p] = Acc()
            c = codes[seg]
            _update(a, (o[seg], s_[seg], of[seg], t[seg], war[seg], rar[seg], lab[seg],
                        depth_d[c], isu_d[c], iss_d[c], c, dobj))
    out = []
    want = 1 if malware else 0
    for p, a in accs.items():
        if a.n < MIN_EVENTS: continue
        f = _finalize(a)
        if f['label'] == want: f['pid'] = p; out.append(f)
    return out


def validate_against_original(files_malware, files_benign, rtol=1e-6):
    import pandas as pd
    bad = 0
    for f, mal in [(x, True) for x in files_malware] + [(x, False) for x in files_benign]:
        df = pd.read_parquet(f, columns=COLS)
        if mal:
            mp = pd.unique(df.loc[df['Label'] == 1, 'Process ID']); df = df[df['Process ID'].isin(mp)]
            ref = [p for p in bl.proc_features(df) if p['label'] == 1]
            new = extract_file(f, malware=True)
        else:
            pids = set(int(x) for x in pd.unique(df['Process ID']))
            ref = [p for p in bl.proc_features(df) if p['label'] == 0]
            new = extract_file(f, pids=pids)
        # original returns processes in groupby-appearance order; align by multiset of rounded n + features
        key = lambda d: (d['n'], round(d['duration_s'], 6), round(d['mean_write_size'], 3))
        ref.sort(key=key); new.sort(key=key)
        ok = len(ref) == len(new)
        worst = 0.0
        if ok:
            for r, n_ in zip(ref, new):
                for k in V0_OLD22 + ['label', 'n']:
                    a, b = float(r[k]), float(n_[k])
                    err = abs(a - b) / max(1.0, abs(a))
                    worst = max(worst, err)
                    if err > rtol: ok = False
        print(f"{'OK ' if ok else 'BAD'} {'mw ' if mal else 'ben'} procs ref={len(ref)} new={len(new)} worst_rel_err={worst:.2e}  {os.path.relpath(f, ROOT)}")
        bad += (not ok)
    return bad


if __name__ == '__main__':
    import glob
    mw = sorted(glob.glob(os.path.join(ROOT, 'dataset_final_for_ai', 'Monti', '**', 'recording_filtered.parquet'), recursive=True))[:2]
    mw += sorted(glob.glob(os.path.join(ROOT, 'dataset_final_for_ai', 'Akira', '**', 'recording_filtered.parquet'), recursive=True))[:1]
    bn = sorted(glob.glob(os.path.join(ROOT, 'dataset_final_for_ai', 'Benign_Only', '**', '*.parquet'), recursive=True))
    bn = [b for b in bn if not any(s in b for s in bl.SKIP_PATH_SUBSTRINGS) and '_filtered' not in os.path.basename(b)][:2]
    sys.exit(1 if validate_against_original(mw, bn) else 0)
