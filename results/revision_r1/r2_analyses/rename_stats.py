"""Per malware process: visible writes, renames, and what happened before the first detection.
Inputs: replay_loss/out/replay_loss_<Fam>.json (p0.00 variant = LOFO evaluation, gate-checked),
dataset run folders.  Event order = Timestamp sort, as in batch_tokenizer.tokenize_parquet_for_pid.
Detection at chunk c (100 events per chunk) -> events [0, min((c+1)*100, n)) were seen.
Usage: python rename_stats.py <data_root> <replay_out_dir> <out_json>"""
import sys, json, os, glob, gc
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
root, rdir, outp = sys.argv[1:4]
CH = 100
res = json.load(open(outp)) if os.path.exists(outp) else {}
for fp in sorted(glob.glob(os.path.join(rdir, "replay_loss_*.json"))):
    d = json.load(open(fp)); fam = d["family"]; v = d["variants"]["p0.00_none_s0"]
    if fam in res: continue
    byrun = {}
    for k, r in v.items():
        run = k.split("/")[0]; pid = int(k.split("|")[1]); byrun.setdefault(run, []).append((pid, r, k))
    fres = {}
    for run, items in sorted(byrun.items()):
        f = os.path.join(root, fam, run, "recording_filtered.parquet")
        pf = pq.ParquetFile(f)
        pids = pa.array([p for p, _, _ in items], type=pf.schema_arrow.field("Process ID").type)
        parts = []
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["Process ID", "Timestamp", "OpCode", "Size (Bytes)"])
            t = t.filter(pc.is_in(t["Process ID"], value_set=pids))
            if t.num_rows: parts.append(t)
        t = pa.concat_tables(parts); del parts
        P = t["Process ID"].to_numpy(); T = t["Timestamp"].to_numpy(); O = t["OpCode"].to_numpy().astype(np.int8)
        S = t["Size (Bytes)"].to_numpy().astype(np.int64); del t
        for pid, r, key in items:
            m = P == pid
            ts = T[m]; op = O[m]; sz = S[m]
            o = np.argsort(ts, kind="quicksort"); op = op[o]; sz = sz[o]
            n = len(op); isw = op == 1; isr = op == 5
            rec = dict(n_events=n, n_write=int(isw.sum()), write_bytes=int(sz[isw].sum()), n_rename=int(isr.sum()),
                       n_read=int((op == 2).sum()), n_events_replay=r["n_events_seen"], fc_chunk=r["fc_chunk"],
                       sus_chunk=r["sus_chunk"], fc_bytes_replay=r["fc_bytes"], max_prob=r["max_prob"])
            for tag in ("fc", "sus"):
                c = r[tag + "_chunk"]
                if c is None: rec[tag] = None; continue
                e = min((c + 1) * CH, n)
                rec[tag] = dict(events_seen=e, writes_before=int(isw[:e].sum()), write_bytes_before=int(sz[:e][isw[:e]].sum()),
                                renames_before=int(isr[:e].sum()))
            fres[key] = rec
        del P, T, O, S; gc.collect()
        print(fam, run, len(items), flush=True)
    res[fam] = fres
    json.dump(res, open(outp + ".tmp", "w")); os.replace(outp + ".tmp", outp)
print("done")
