"""Per-second event rates in the recorded dataset (context for the ring-buffer loss knee).
Reads only Timestamp, Label, Process ID, OpCode from each recording.parquet (malware runs)
and each balanced_*.parquet (benign workloads). Writes dataset_rates.json.
Caveat: recordings were captured by the sensor itself, so rates are lower bounds if that
sensor dropped events.
"""
import json, os, sys, glob
import numpy as np
import pyarrow.parquet as pq
from multiprocessing import Pool

ROOT = sys.argv[1]
OUT = sys.argv[2]
COLS = ["Timestamp", "Label", "Process ID", "OpCode"]

def win_max(c, w):
    """highest mean events/s over any w consecutive seconds"""
    if len(c) < w:
        return float(c.sum()) / w
    cs = np.concatenate(([0], np.cumsum(c)))
    return float((cs[w:] - cs[:-w]).max()) / w


def stats(path):
    try:
        pf = pq.ParquetFile(path)
        md = pf.metadata
        ci = pf.schema_arrow.get_field_index("Timestamp")
        t0 = None
        for g in range(md.num_row_groups):
            st = md.row_group(g).column(ci).statistics
            if st is None or not st.has_min_max:
                t0 = None
                break
            t0 = st.min if t0 is None else min(t0, st.min)
        if t0 is None:
            t0 = float(np.nanmin(pq.read_table(path, columns=["Timestamp"]).column(0).to_numpy()))
        allc = np.zeros(1, np.int64)
        mwc = np.zeros(1, np.int64)
        per = {}
        ops = {}
        n = n_mw = 0
        tmax = t0
        for b in pf.iter_batches(batch_size=1000000, columns=COLS):
            ts = b.column(0).to_numpy(zero_copy_only=False)
            lab = b.column(1).to_numpy(zero_copy_only=False)
            pid = b.column(2).to_numpy(zero_copy_only=False)
            op = b.column(3).to_numpy(zero_copy_only=False)
            n += len(ts)
            tmax = max(tmax, float(np.nanmax(ts)))
            sec = (ts - t0).astype(np.int64)
            c = np.bincount(sec)
            if len(c) > len(allc):
                allc = np.pad(allc, (0, len(c) - len(allc)))
            allc[:len(c)] += c
            u, k = np.unique(op, return_counts=True)
            for a, v in zip(u.tolist(), k.tolist()):
                ops[str(a)] = ops.get(str(a), 0) + v
            mw = lab == 1
            if mw.any():
                n_mw += int(mw.sum())
                c = np.bincount(sec[mw])
                if len(c) > len(mwc):
                    mwc = np.pad(mwc, (0, len(c) - len(mwc)))
                mwc[:len(c)] += c
                key = pid[mw].astype(np.int64) * 10000000 + sec[mw]
                u, k = np.unique(key, return_counts=True)
                for a, v in zip(u.tolist(), k.tolist()):
                    per[a] = per.get(a, 0) + v
    except Exception as e:
        return {"path": path, "error": repr(e)}
    if n == 0:
        return {"path": os.path.relpath(path, ROOT), "n": 0}
    r = {"path": os.path.relpath(path, ROOT), "n": int(n), "dur_s": float(tmax - t0), "n_mw": int(n_mw),
         "all_p50": float(np.percentile(allc, 50)), "all_p99": float(np.percentile(allc, 99)),
         "all_max": int(allc.max()), "all_mean": float(n / max(len(allc), 1)), "opcodes": ops,
         "all_max10": win_max(allc, 10), "all_max30": win_max(allc, 30)}
    if n_mw:
        act = mwc[mwc > 0]
        r.update({"mw_max": int(mwc.max()), "mw_p99_active": float(np.percentile(act, 99)),
                  "mw_p50_active": float(np.percentile(act, 50)), "mw_active_s": int(len(act)),
                  "mw_proc_max": int(max(per.values())),
                  "mw_max10": win_max(mwc, 10), "mw_max30": win_max(mwc, 30)})
    return r

if __name__ == "__main__":
    mal = [p for p in glob.glob(os.path.join(ROOT, "*", "RUN_*", "recording.parquet"))
           if os.sep + "Benign_Only" + os.sep not in p]
    ben = glob.glob(os.path.join(ROOT, "Benign_Only", "balanced_*.parquet"))
    print("malware recordings:", len(mal), "benign recordings:", len(ben), flush=True)
    with Pool(4) as pool:
        rm = pool.map(stats, mal, chunksize=1)
        rb = pool.map(stats, ben, chunksize=1)
    json.dump({"root": ROOT, "malware": rm, "benign": rb}, open(OUT, "w"), indent=0)
    print("written", OUT, flush=True)
