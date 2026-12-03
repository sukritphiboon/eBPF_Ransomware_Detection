#!/usr/bin/env python3
"""Replay REAL ransomware recordings through BOTH live detectors (RF + prototype).

Feeds the actual VFS event stream of real malware processes (Label==1) from the
dataset parquets through the SAME LiveRF / LiveULSTM classes used in the live VPS
bare-vs-bare test — so this is the real-malware-I/O analogue of that comparison,
with NO malware executed (replay of recorded VFS metadata only).

Per malware process, for each model: detection (alert chunk, sustained>=3 @0.30),
MBD (cumulative WRITE-KB at first alert), max prob, and per-process state bytes
(RF growing path-set vs prototype constant hidden + read-map). Aggregates per
family + overall: detection rate, MBD3 (P75), mean/median per-process state.

  uv run python ML_Pipeline/evaluation/replay_real_recordings.py \
      --families BlackBasta Akira SougoLock Nitrogen RansomEXX --per-family 3 --cap 50000
"""
import argparse, glob, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "inference"))
import torch
from trace_realtime_rf import LiveRF
from trace_realtime_ulstm_bench import LiveULSTM
from tokenizer import remap_opcode, tokenize_event
from model_loader import load_model

COLS = ["Timestamp", "OpCode", "Offset (Bytes)", "Size (Bytes)", "Label", "Process ID", "Path Name"]
OP_WRITE, OP_READ, OP_RENAME = 1, 2, 5
CHUNK = 100; THRESH = 0.30; SUSTAIN = 3; MIN_EVENTS = 5


def run_rf(rf, ip, events):
    """events: list of (op,size,offset,path,ts). Returns (alert_chunk, mbd_kb, maxp, state_bytes, n)."""
    st = LiveRF(); chunk = 0; maxp = 0.0; hi = 0; ach = -1; akb = -1.0; cwb = 0
    for op, size, off, path, ts in events:
        if op == OP_WRITE: cwb += size
        st.update(op, size, off, path, ts)
        if st.since >= CHUNK:
            st.since = 0; chunk += 1
            p = float(rf.predict_proba(st.features())[0, ip]); maxp = max(maxp, p)
            hi = hi + 1 if p >= THRESH else 0
            if hi >= SUSTAIN and ach < 0:
                ach = chunk; akb = cwb / 1024.0
    return ach, akb, maxp, st.state_bytes(), st.n


def run_ulstm(model, device, events):
    st = LiveULSTM(); chunk = 0; maxp = 0.0; hi = 0; ach = -1; akb = -1.0; cwb = 0; CT = CHUNK * 2
    for op, size, off, path, ts in events:
        if op == OP_WRITE: cwb += size
        if st.prev_ts is None: st.prev_ts = ts
        t1, t2 = tokenize_event(ts, remap_opcode(op), size, off, st.prev_ts, path, st.last_read_map)
        st.token_buffer.append(t1); st.token_buffer.append(t2); st.prev_ts = ts; st.n += 1
        if op == OP_WRITE: st.wb += size
        if len(st.token_buffer) >= CT:
            ch = st.token_buffer[:CT]; st.token_buffer = st.token_buffer[CT:]; chunk += 1
            with torch.no_grad():
                logits, st.hidden = model(torch.tensor([ch], dtype=torch.long, device=device), st.hidden)
                st.hidden = (st.hidden[0].detach(), st.hidden[1].detach())
            p = float(torch.sigmoid(logits).item()); maxp = max(maxp, p)
            hi = hi + 1 if p >= THRESH else 0
            if hi >= SUSTAIN and ach < 0:
                ach = chunk; akb = cwb / 1024.0
    return ach, akb, maxp, st.state_bytes(), st.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["BlackBasta", "Akira", "SougoLock", "Nitrogen", "RansomEXX"])
    ap.add_argument("--data-root", default=os.path.join(ROOT, "dataset_final_for_ai"))
    ap.add_argument("--rf", default=os.path.join(ROOT, "results/bench/rf_models/streaming/rf_stream_final_all_families.joblib"))
    ap.add_argument("--ulstm", default=os.path.join(ROOT, "models/clear_ulstm_merged_final.pth"))
    ap.add_argument("--per-family", type=int, default=3)
    ap.add_argument("--cap", type=int, default=50000, help="max events per process (bounds runtime + memory horizon)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/bench/replay_real_rf_vs_ulstm.json"))
    args = ap.parse_args()

    import joblib
    rf = joblib.load(args.rf)
    try: rf.n_jobs = 1
    except Exception: pass
    ip = list(rf.classes_).index(1)
    device = torch.device("cpu")
    model, _ = load_model(args.ulstm, device)
    print(f"[load] RF feats={rf.n_features_in_} | uLSTM={os.path.basename(args.ulstm)} | cap={args.cap}/proc")

    rows = []
    for fam in args.families:
        files = sorted(glob.glob(os.path.join(args.data_root, fam, "**", "recording_filtered.parquet"), recursive=True))[:args.per_family]
        for f in files:
            run = os.path.basename(os.path.dirname(f))
            try:
                df = pd.read_parquet(f, columns=COLS)
            except Exception as e:
                print(f"  WARN {f}: {e}"); continue
            mal = pd.unique(df.loc[df["Label"] == 1, "Process ID"])
            df = df[df["Process ID"].isin(mal)].sort_values(["Process ID", "Timestamp"], kind="stable")
            for pid, idx in df.groupby("Process ID", sort=False).indices.items():
                g = df.iloc[idx]
                if len(g) < MIN_EVENTS: continue
                g = g.iloc[:args.cap]
                ev = list(zip(g["OpCode"].to_numpy(), g["Size (Bytes)"].to_numpy(),
                              g["Offset (Bytes)"].to_numpy(),
                              g["Path Name"].fillna("").astype(str).to_numpy(),
                              g["Timestamp"].to_numpy(dtype=float)))
                ra = run_rf(rf, ip, ev); ua = run_ulstm(model, device, ev)
                rows.append(dict(family=fam, run=run, pid=int(pid), events=len(ev),
                                 rf_alert_chunk=ra[0], rf_mbd_kb=round(ra[1], 1), rf_maxp=round(ra[2], 4), rf_state_kb=round(ra[3]/1024, 2),
                                 ul_alert_chunk=ua[0], ul_mbd_kb=round(ua[1], 1), ul_maxp=round(ua[2], 4), ul_state_kb=round(ua[3]/1024, 2)))
                print(f"  {fam}/{run} pid={pid} n={len(ev)} | RF alert@{ra[0]} mbd={ra[1]:.0f}KB st={ra[3]/1024:.1f}KB | uLSTM alert@{ua[0]} mbd={ua[1]:.0f}KB st={ua[3]/1024:.1f}KB")

    def agg(key_alert, key_mbd, key_state):
        det = [r for r in rows if r[key_alert] >= 0]
        mbds = [r[key_mbd] for r in det]
        states = [r[key_state] for r in rows]
        return dict(n=len(rows), detected=len(det),
                    mbd3_p75_kb=round(float(np.percentile(mbds, 75)), 1) if mbds else None,
                    mbd_median_kb=round(float(np.median(mbds)), 1) if mbds else None,
                    mean_state_kb=round(float(np.mean(states)), 2) if states else None,
                    median_state_kb=round(float(np.median(states)), 2) if states else None)
    summary = dict(rf=agg("rf_alert_chunk", "rf_mbd_kb", "rf_state_kb"),
                   ulstm=agg("ul_alert_chunk", "ul_mbd_kb", "ul_state_kb"),
                   cap=args.cap, families=args.families, rows=rows)
    json.dump(summary, open(args.out, "w"), indent=2)
    print("\n==== SUMMARY (real ransomware I/O replay) ====")
    for m in ("rf", "ulstm"):
        s = summary[m]
        print(f"  {m:6s}: detected {s['detected']}/{s['n']} | MBD3 P75 {s['mbd3_p75_kb']} KB | "
              f"median state {s['median_state_kb']} KB (mean {s['mean_state_kb']})")
    print(f"  state ratio RF/uLSTM (median) = {round(summary['rf']['median_state_kb']/summary['ulstm']['median_state_kb'],2)}x")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
