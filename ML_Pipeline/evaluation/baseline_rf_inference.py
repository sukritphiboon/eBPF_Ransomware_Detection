"""RF inference test — deployment latency / per-process state + detection replay vs the prototype.

The learned-baseline experiments showed RF matches/beats the prototype on detection
QUALITY (AUC, MBD3, MDR); the prototype's remaining justification is real-time
deployability. This measures it instead of asserting it:

  (1) bench  — streaming-RF inference latency (predict-only AND full per-chunk) +
               per-process state size, head-to-head with Table 4.9 (latency.json
               median 0.838 ms/chunk; test5 512 B/PID fixed hidden state).
  (2) replay — per-chunk detection on the SAME Akira/SougoLock runs the prototype
               replays (results/vm_test/{akira,sougolock}_replay.json), emitting the
               replay_per_chunk schema for a side-by-side.

`IncrementalRFDetector` is the honest deployment path: per-PID state updated chunk by
chunk — constant-size accumulators PLUS a GROWING unique-path set (n_unique_paths is the
#1 streaming feature). Its boundary features are gated == baseline_streaming.cumulative_snapshots
so detections stay consistent with the reported MBD3 numbers.

Outputs: results/bench/baseline_rf_latency.json
         results/replay/rf/{akira,sougolock}_rf_replay.json
         results/ch4/table_rf_vs_ulstm_inference.{md,csv}
Usage:   uv run python ML_Pipeline/evaluation/baseline_rf_inference.py [--mode both|bench|replay]
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "ML_Pipeline", "evaluation"))
import baseline_streaming as BS  # noqa: E402  (cumulative_snapshots, FEATURES, COLS, regexes, op codes)

STREAM_MODEL = os.path.join(ROOT, "results", "bench", "rf_models", "streaming", "rf_stream_final_all_families.joblib")
THRESHOLD = 0.30
REPLAYS = {"akira": os.path.join(ROOT, "results", "vm_test", "akira_replay.json"),
           "sougolock": os.path.join(ROOT, "results", "vm_test", "sougolock_replay.json")}


class IncrementalRFDetector:
    """Per-PID streaming state updated per chunk (the deployment inference path)."""
    __slots__ = ("n", "nw", "nr", "nrn", "cum_wb", "cum_war", "cum_rar", "cum_depth",
                 "cum_inplace", "cum_user", "cum_sys", "ts_first", "ts_last", "paths")

    def __init__(self):
        self.n = self.nw = self.nr = self.nrn = 0
        self.cum_wb = self.cum_war = self.cum_rar = self.cum_depth = 0.0
        self.cum_inplace = self.cum_user = self.cum_sys = 0.0
        self.ts_first = None; self.ts_last = 0.0
        self.paths = set()

    def update_chunk(self, op, sz, off, ts, war, rar, paths, depth, is_user, is_sys):
        is_w = op == BS.WRITE_OP
        self.n += len(op)
        self.nw += int(is_w.sum()); self.nr += int((op == BS.READ_OP).sum()); self.nrn += int((op == BS.RENAME_OP).sum())
        self.cum_wb += float(sz[is_w].sum())
        self.cum_war += float(war.sum()); self.cum_rar += float(rar.sum())
        self.cum_depth += float(depth.sum())
        self.cum_inplace += float((is_w & (off == 0)).sum())
        self.cum_user += float((is_w & is_user).sum()); self.cum_sys += float((is_w & is_sys).sum())
        if self.ts_first is None and len(ts):
            self.ts_first = float(ts[0])
        if len(ts):
            self.ts_last = float(ts[-1])
        self.paths.update(paths.tolist())

    def features(self):
        n = self.n; cw = max(self.nw, 1); dur = self.ts_last - (self.ts_first or 0.0)
        v = {"write_ratio": self.nw / n, "read_ratio": self.nr / n, "rename_ratio": self.nrn / n,
             "log_total_events": float(np.log1p(n)), "log_total_write_bytes": float(np.log1p(self.cum_wb)),
             "war_rate": self.cum_war / n, "rar_rate": self.cum_rar / n, "mean_write_size": self.cum_wb / cw,
             "duration_s": dur, "events_per_s": n / max(dur, 1e-6), "n_unique_paths": float(len(self.paths)),
             "mean_path_depth": self.cum_depth / n, "frac_writes_user_data": self.cum_user / cw,
             "frac_writes_system": self.cum_sys / cw, "frac_inplace_writes": self.cum_inplace / cw}
        return np.array([v[k] for k in BS.FEATURES], dtype=np.float64)

    def state_bytes(self):
        """Approx per-PID state: fixed accumulators + the growing path set."""
        fixed = 13 * 8  # ~13 python scalars
        pathset = sum(len(p) for p in self.paths) + 56 * len(self.paths)  # chars + per-entry set/str overhead
        return fixed, int(pathset)


def _derived(df_pid):
    df_pid = df_pid.sort_values("Timestamp", kind="stable")
    paths = df_pid["Path Name"].fillna("").astype(str)
    return {"op": df_pid["OpCode"].to_numpy(), "sz": df_pid["Size (Bytes)"].to_numpy(np.float64),
            "off": df_pid["Offset (Bytes)"].to_numpy(np.float64), "ts": df_pid["Timestamp"].to_numpy(np.float64),
            "war": df_pid["WaR_overlap"].fillna(0).to_numpy(np.float64),
            "rar": df_pid["RaR_overlap"].fillna(0).to_numpy(np.float64),
            "paths": paths.to_numpy(), "depth": paths.str.count("/").to_numpy(np.float64),
            "is_user": paths.str.match(BS._USER_RE).to_numpy(), "is_sys": paths.str.match(BS._SYS_RE).to_numpy()}


def _stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def _rel(p):
    return os.path.normpath(os.path.join(ROOT, p.replace("\\", "/")))


def load_rf():
    rf = joblib.load(STREAM_MODEL)
    try:
        rf.n_jobs = 1
    except Exception:
        pass
    return rf, list(rf.classes_).index(1)


def run_bench(rf, ip):
    j = json.load(open(REPLAYS["sougolock"], encoding="utf-8"))   # multi-chunk malware PID
    pq = _rel(j["parquet"]); pid = int(next(iter(j["pids"])))
    d = _derived(pd.read_parquet(pq, columns=BS.COLS).query("`Process ID` == @pid"))
    n = len(d["op"]); C = BS.CHUNK; nb = (n + C - 1) // C
    det = IncrementalRFDetector()
    rf.predict_proba(np.zeros((1, len(BS.FEATURES))))  # predict warmup
    feat_ms, pred_ms, set_growth = [], [], []
    for c in range(nb):
        a, b = c * C, min((c + 1) * C, n)
        t0 = time.perf_counter()
        det.update_chunk(d["op"][a:b], d["sz"][a:b], d["off"][a:b], d["ts"][a:b], d["war"][a:b],
                         d["rar"][a:b], d["paths"][a:b], d["depth"][a:b], d["is_user"][a:b], d["is_sys"][a:b])
        feat = det.features()
        t1 = time.perf_counter()
        rf.predict_proba(feat.reshape(1, -1))
        t2 = time.perf_counter()
        # warmup: skip the first chunk (cold predict path) from the stats
        if c > 0:
            feat_ms.append((t1 - t0) * 1000); pred_ms.append((t2 - t1) * 1000)
        set_growth.append(len(det.paths))
    full_ms = [f + p for f, p in zip(feat_ms, pred_ms)]

    fixed_b, pathset_b = det.state_bytes()
    ulstm = json.load(open(os.path.join(ROOT, "results", "bench", "latency.json"), encoding="utf-8"))
    mem = json.load(open(os.path.join(ROOT, "results", "bench", "test5_memory_footprint.json"), encoding="utf-8"))
    pred = _stats(pred_ms); full = _stats(full_ms); feats = _stats(feat_ms)
    out = {
        "_meta": {"model": "rf_stream_final_all_families.joblib", "n_estimators": 300,
                  "bench_run": f"{j['family']} {j['run_id']} pid {pid}", "n_chunks": nb,
                  "note": "predict_only = RF analog of the prototype's forward-only latency (Table 4.9 "
                          "excludes tokenisation); full_per_chunk = incremental feature update + predict "
                          "(the honest deployment cost). CPU."},
        "predict_only": {**pred, "throughput_chunks_per_sec": 1000.0 / pred["mean_ms"]},
        "feature_update": {**feats},
        "full_per_chunk": {**full, "throughput_chunks_per_sec": 1000.0 / full["mean_ms"],
                           "throughput_events_per_sec": BS.CHUNK * 1000.0 / full["mean_ms"]},
        "per_pid_state": {"fixed_accumulator_bytes": fixed_b,
                          "unique_path_set_final": set_growth[-1],
                          "unique_path_set_bytes_approx": pathset_b,
                          "total_state_bytes_approx": fixed_b + pathset_b,
                          "set_growth_min_max": [int(min(set_growth)), int(max(set_growth))],
                          "note": "RF streaming state grows with distinct paths (n_unique_paths feature); "
                                  "unbounded per long-lived process."},
        "ulstm_reference": {"forward_ms_median": ulstm["median_ms"],
                            "forward_throughput_events_per_sec": ulstm["throughput_events_per_sec"],
                            "per_pid_state_bytes": 512,
                            "per_pid_state_note": mem["comment"]},
    }
    os.makedirs(os.path.join(ROOT, "results", "bench"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "bench", "baseline_rf_latency.json"), "w", encoding="utf-8"), indent=2)
    print(f"[bench] {j['family']} pid {pid}: predict-only median {pred['median_ms']:.4f} ms | "
          f"full/chunk median {full['median_ms']:.4f} ms | uLSTM forward 0.838 ms")
    print(f"[bench] per-PID state: RF ~{fixed_b}B fixed + {set_growth[-1]} paths (~{pathset_b}B) "
          f"vs uLSTM 512B fixed")
    return out


def run_replay_one(rf, ip, jpath, threshold):
    j = json.load(open(jpath, encoding="utf-8"))
    pq = _rel(j["parquet"]); pid = int(next(iter(j["pids"]))); u = j["pids"][str(pid)]
    dp = pd.read_parquet(pq, columns=BS.COLS).query("`Process ID` == @pid").sort_values("Timestamp", kind="stable")
    X, cumkb = BS.cumulative_snapshots(dp)
    probs = rf.predict_proba(X)[:, ip]
    op = dp["OpCode"].to_numpy(); n = len(op); C = BS.CHUNK
    timeline = []
    for c in range(len(X)):
        a, b = c * C, min((c + 1) * C, n)
        seg = op[a:b]
        timeline.append({"chunk": c, "n_events": int(b - a), "prob": float(probs[c]),
                         "cum_write_bytes": int(round(cumkb[c] * 1024)),
                         "ops": {"WRITE": int((seg == BS.WRITE_OP).sum()), "READ": int((seg == BS.READ_OP).sum()),
                                 "RENAME": int((seg == BS.RENAME_OP).sum())}})
    hit = np.where(probs >= threshold)[0]
    fa = int(hit[0]) if len(hit) else None
    rf_out = {"model": "rf_stream_final_all_families.joblib", "parquet": j["parquet"], "family": j["family"],
              "run_id": j["run_id"], "pid": pid, "decision_threshold": threshold, "n_chunks": int(len(X)),
              "max_prob": float(probs.max()), "first_alert_chunk": fa,
              "mbd_kb": (float(cumkb[fa]) if fa is not None else None), "timeline": timeline}
    os.makedirs(os.path.join(ROOT, "results", "replay", "rf"), exist_ok=True)
    tag = os.path.basename(jpath).split("_")[0]
    json.dump(rf_out, open(os.path.join(ROOT, "results", "replay", "rf", f"{tag}_rf_replay.json"), "w", encoding="utf-8"), indent=2)
    return {"family": j["family"], "pid": pid,
            "rf_alert_chunk": fa, "rf_mbd_kb": rf_out["mbd_kb"], "rf_max_prob": round(rf_out["max_prob"], 4),
            "ulstm_alert_chunk": u["first_alert_chunk"], "ulstm_mbd_kb": u.get("mbd3_kb"),
            "ulstm_max_prob": round(u["max_prob"], 4)}


def write_table(bench, rows):
    out = os.path.join(ROOT, "results", "ch4", "table_rf_vs_ulstm_inference.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("**Inference / real-time comparison — streaming RF vs prototype (CPU).**\n\n")
        if bench:
            po, fp, st, ur = bench["predict_only"], bench["full_per_chunk"], bench["per_pid_state"], bench["ulstm_reference"]
            f.write("Latency is per 100-event chunk on CPU. RF *predict-only* is the analog of the prototype's "
                    "forward-only number (Table 4.9, which excludes tokenisation); *full per-chunk* adds the "
                    "incremental feature update (the honest deployment cost).\n\n")
            f.write("| Metric | RF (streaming) | prototype (μLSTM) |\n|---|--:|--:|\n")
            f.write(f"| Predict-only median (ms/chunk) | {po['median_ms']:.4f} | {ur['forward_ms_median']:.3f} |\n")
            f.write(f"| Full per-chunk median (ms/chunk) | {fp['median_ms']:.4f} | — (tokenise+forward) |\n")
            f.write(f"| Throughput (events/s, full) | {fp['throughput_events_per_sec']:,.0f} | {ur['forward_throughput_events_per_sec']:,.0f} |\n")
            f.write(f"| Per-PID state | ~{st['fixed_accumulator_bytes']} B fixed + **{st['unique_path_set_final']} paths (~{st['unique_path_set_bytes_approx']:,} B, grows)** | **512 B fixed** |\n\n")
        f.write("Detection replay (same run/PID as the prototype's final-model replay, threshold 0.30):\n\n")
        f.write("| Family / PID | RF alert chunk | RF MBD (KB) | RF max prob | μLSTM alert chunk | μLSTM MBD (KB) | μLSTM max prob |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|\n")
        for r in rows:
            rm = f"{r['rf_mbd_kb']:.3f}" if r["rf_mbd_kb"] is not None else "miss"
            um = f"{r['ulstm_mbd_kb']:.3f}" if isinstance(r["ulstm_mbd_kb"], (int, float)) else "n/a"
            f.write(f"| {r['family']} / {r['pid']} | {r['rf_alert_chunk']} | {rm} | {r['rf_max_prob']} | "
                    f"{r['ulstm_alert_chunk']} | {um} | {r['ulstm_max_prob']} |\n")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "ch4", "table_rf_vs_ulstm_inference.csv"), index=False)
    print(f"[table] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["both", "bench", "replay"], default="both")
    args = ap.parse_args()
    rf, ip = load_rf()
    print(f"loaded {os.path.basename(STREAM_MODEL)} | n_features={rf.n_features_in_}")
    bench = run_bench(rf, ip) if args.mode in ("both", "bench") else None
    rows = []
    if args.mode in ("both", "replay"):
        for tag, jp in REPLAYS.items():
            r = run_replay_one(rf, ip, jp, THRESHOLD)
            rows.append(r)
            print(f"[replay] {r['family']} pid {r['pid']}: RF alert@chunk {r['rf_alert_chunk']} "
                  f"MBD {r['rf_mbd_kb']} KB (maxP {r['rf_max_prob']}) | uLSTM alert@chunk {r['ulstm_alert_chunk']} MBD {r['ulstm_mbd_kb']}")
    if rows or bench:
        write_table(bench, rows)


if __name__ == "__main__":
    main()
