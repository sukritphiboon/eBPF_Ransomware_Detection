"""Streaming aggregate-feature RF baseline -- MBD3 / early-detection vs the micro-LSTM (CLEAR-faithful).

The whole-process baseline (baseline_learned.py) showed RF/SVM tie the uLSTM on
*AUC* -- which is the expected CLEAR result (CLEAR Table 3: RF AUC 0.9958 ~ uLSTM
0.9997). AUC is NOT where CLEAR's command model wins; it wins on MDR @ a stringent
FAR and on **MBD3 (bytes-to-detection)**. CLEAR's RF is a *per-chunk* model and so
detects ~5.7x later (286 MB vs 50 MB). This script builds the missing comparison on
our VFS data: a STREAMING aggregate RF that emits a decision every 100 events, so it
produces an MBD3 directly comparable to the prototype's Table 4.6.

Design (fair to the stateful uLSTM AND analogous to CLEAR's per-chunk RF):
  - Unit: cumulative-feature snapshot at every 100-event chunk boundary. "Cumulative"
    (events 0..k) gives the RF the same information horizon the stateful uLSTM has at
    chunk k -- a fair, if generous, baseline.
  - 15 cumulative features (the discriminative, vectorisable subset of the 22 in
    baseline_learned: opcode mix, log volume, mean write size, CLEAR war/rar rates,
    n_unique_paths, path depth, path-class write fractions, in-place fraction, timing).
  - LOFO (seed 42): train per-chunk snapshots from the other 13 families' malware +
    a 5000-benign sample; test on the held-out family.
  - Operating point: per fold, calibrate the RF threshold so the benign per-PROCESS
    false-alarm rate matches THAT fold's uLSTM benign FAR (= FP/(FP+TN) from
    lofo_merged) -- so MBD3 is compared at a matched FAR, not a different one.
  - Detection: first chunk whose cumulative prob >= threshold; MBD = cumulative WRITE
    bytes at that chunk; MBD3 = P75 over detected procs (KB); MDR = % never detected.

Outputs: results/ch4/table_streaming_baseline_mbd3.{md,csv}, results/bench/streaming_baseline_rf.json
Usage:   uv run python ML_Pipeline/evaluation/baseline_streaming.py [--data-root D --out-dir O]
"""
from __future__ import annotations
import argparse, glob, json, os, re, time, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WRITE_OP, READ_OP, RENAME_OP = 1, 2, 5
CHUNK = 100
MIN_EVENTS = 5
SEED = 42
BENIGN_CAP = 5000
TRAIN_SNAPS_PER_PROC = 30        # cumulative snapshots sampled per training proc
BENIGN_SNAP_CAP = 100            # boundary snapshots kept per benign proc (train + FAR)

FAMILIES = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
            "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
            "Sodinokibi", "SougoLock"]
COLS = ["Timestamp", "OpCode", "Offset (Bytes)", "Size (Bytes)",
        "Label", "Process ID", "Path Name", "WaR_overlap", "RaR_overlap"]
SYSTEM_PATHS = ("/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/", "/snap/",
                "/proc/", "/sys/", "/run/", "/tmp/", "/dev/")
USER_DATA_PATHS = ("/home/", "/media/", "/mnt/", "/opt/", "/srv/", "/root/")
FEATURES = ["write_ratio", "read_ratio", "rename_ratio", "log_total_events",
            "log_total_write_bytes", "war_rate", "rar_rate", "mean_write_size",
            "duration_s", "events_per_s", "n_unique_paths", "mean_path_depth",
            "frac_writes_user_data", "frac_writes_system", "frac_inplace_writes"]
_USER_RE = re.compile("^(" + "|".join(re.escape(p) for p in USER_DATA_PATHS) + ")")
_SYS_RE = re.compile("^(" + "|".join(re.escape(p) for p in SYSTEM_PATHS) + ")")


def cumulative_snapshots(df_proc: pd.DataFrame):
    """One process (already time-sorted). Returns (X[k,F], cum_write_kb[k]) at chunk boundaries."""
    n = len(df_proc)
    op = df_proc["OpCode"].to_numpy()
    sz = df_proc["Size (Bytes)"].to_numpy(dtype=np.float64)
    off = df_proc["Offset (Bytes)"].to_numpy(dtype=np.float64)
    ts = df_proc["Timestamp"].to_numpy(dtype=np.float64)
    war = df_proc["WaR_overlap"].fillna(0).to_numpy(dtype=np.float64)
    rar = df_proc["RaR_overlap"].fillna(0).to_numpy(dtype=np.float64)
    paths = df_proc["Path Name"].fillna("").astype(str)
    depth = paths.str.count("/").to_numpy(dtype=np.float64)
    is_user = paths.str.match(_USER_RE).to_numpy()
    is_sys = paths.str.match(_SYS_RE).to_numpy()

    is_w = op == WRITE_OP
    total = np.arange(1, n + 1, dtype=np.float64)
    cum_w = np.cumsum(is_w); cw = np.maximum(cum_w, 1.0)
    cum_wb = np.cumsum(np.where(is_w, sz, 0.0))
    cum_upath = np.cumsum(~paths.duplicated().to_numpy())
    dur = ts - ts[0]
    feat_full = {
        "write_ratio": cum_w / total,
        "read_ratio": np.cumsum(op == READ_OP) / total,
        "rename_ratio": np.cumsum(op == RENAME_OP) / total,
        "log_total_events": np.log1p(total),
        "log_total_write_bytes": np.log1p(cum_wb),
        "war_rate": np.cumsum(war) / total,
        "rar_rate": np.cumsum(rar) / total,
        "mean_write_size": cum_wb / cw,
        "duration_s": dur,
        "events_per_s": total / np.maximum(dur, 1e-6),
        "n_unique_paths": cum_upath.astype(np.float64),
        "mean_path_depth": np.cumsum(depth) / total,
        "frac_writes_user_data": np.cumsum(is_w & is_user) / cw,
        "frac_writes_system": np.cumsum(is_w & is_sys) / cw,
        "frac_inplace_writes": np.cumsum(is_w & (off == 0)) / cw,
    }
    b = list(range(CHUNK - 1, n, CHUNK))
    if not b or b[-1] != n - 1:
        b.append(n - 1)
    b = np.array(b)
    X = np.column_stack([feat_full[k][b] for k in FEATURES])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # cache compact
    return X, cum_wb[b] / 1024.0


def malware_snapshots(f: str):
    """Per malware (Label==1) process: (X, cum_write_kb) full boundary snapshots."""
    try:
        df = pd.read_parquet(f, columns=COLS)
    except Exception as e:
        print(f"  WARN {f}: {e}"); return []
    mal = pd.unique(df.loc[df["Label"] == 1, "Process ID"])
    if len(mal) == 0:
        return []
    df = df[df["Process ID"].isin(mal)].sort_values(["Process ID", "Timestamp"], kind="stable")
    out = []
    for _pid, idx in df.groupby("Process ID", sort=False).indices.items():
        g = df.iloc[idx]
        if len(g) < MIN_EVENTS:
            continue
        out.append(cumulative_snapshots(g))
    return out


def scan_benign_index(files):
    idx = []
    for i, f in enumerate(files):
        try:
            df = pd.read_parquet(f, columns=["Process ID", "Label"])
        except Exception as e:
            print(f"  WARN {f}: {e}"); continue
        g = df.groupby("Process ID")
        n = g.size(); lab = g["Label"].max()
        keep = (lab.to_numpy() == 0) & (n.to_numpy() >= MIN_EVENTS)
        idx.extend((f, int(pid)) for pid in n.index[keep])
        if (i + 1) % 40 == 0:
            print(f"    scan {i+1}/{len(files)}, {len(idx)} benign procs")
    return idx


def benign_snapshots(sel):
    """Per selected benign proc: boundary snapshots, capped to BENIGN_SNAP_CAP (linspace)."""
    by_file = defaultdict(set)
    for f, pid in sel:
        by_file[f].add(pid)
    out = []
    for f, pids in by_file.items():
        try:
            df = pd.read_parquet(f, columns=COLS)
        except Exception as e:
            print(f"  WARN {f}: {e}"); continue
        df = df[df["Process ID"].isin(pids)].sort_values(["Process ID", "Timestamp"], kind="stable")
        for _pid, idx in df.groupby("Process ID", sort=False).indices.items():
            g = df.iloc[idx]
            if len(g) < MIN_EVENTS:
                continue
            X, _ = cumulative_snapshots(g)
            if len(X) > BENIGN_SNAP_CAP:
                X = X[np.linspace(0, len(X) - 1, BENIGN_SNAP_CAP).astype(int)]
            out.append(X)
    return out


def sample_rows(snaps, cap):
    """Stack a spread sample of <=cap snapshot rows per (X,_) or X entry."""
    rows = []
    for s in snaps:
        X = s[0] if isinstance(s, tuple) else s
        if len(X) == 0:
            continue
        take = X if len(X) <= cap else X[np.linspace(0, len(X) - 1, cap).astype(int)]
        rows.append(take)
    return np.vstack(rows) if rows else np.empty((0, len(FEATURES)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.join(ROOT, "dataset_final_for_ai"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--lofo-dir", default=os.path.join(ROOT, "ML_Pipeline", "logs", "lofo_merged"))
    args = ap.parse_args()
    t0 = time.time(); rng = np.random.default_rng(SEED)
    warnings.filterwarnings("ignore")
    DATA = args.data_root
    out_ch4 = args.out_dir or os.path.join(ROOT, "results", "ch4")
    out_bench = args.out_dir or os.path.join(ROOT, "results", "bench")
    os.makedirs(out_ch4, exist_ok=True); os.makedirs(out_bench, exist_ok=True)
    model_dir = os.path.join(out_bench, "rf_models", "streaming")
    os.makedirs(model_dir, exist_ok=True)

    # uLSTM reference: AUC, MBD3_KB, MDR, and benign FAR = FP/(FP+TN) per family
    uref = {}
    for fam in FAMILIES:
        m = json.load(open(os.path.join(args.lofo_dir, f"{fam}.json"), encoding="utf-8"))["metrics"]
        far = m["FP"] / max(m["FP"] + m["TN"], 1)
        uref[fam] = {"MBD3_KB": m.get("MBD3_KB"), "MDR": m["MDR"], "FAR": far}

    # benign split (mirror build_lofo_split) + snapshots (fold-independent)
    benign_files = sorted(glob.glob(os.path.join(DATA, "Benign_Only", "**", "*.parquet"), recursive=True))
    b_trainval, _b_test = train_test_split(benign_files, test_size=0.2, random_state=SEED)
    b_train, _bv = train_test_split(b_trainval, test_size=0.125, random_state=SEED)
    print(f"Benign files: {len(benign_files)} -> train {len(b_train)}")
    btr_idx = scan_benign_index(b_train)
    sel = [btr_idx[i] for i in sorted(rng.choice(len(btr_idx), min(BENIGN_CAP, len(btr_idx)), replace=False))]
    print(f"Benign pool {len(btr_idx)} -> sample {len(sel)}; extracting cumulative snapshots...")
    benX = benign_snapshots(sel)                       # list of X per benign proc
    Xb_train_rows = sample_rows(benX, TRAIN_SNAPS_PER_PROC)
    print(f"  benign procs {len(benX)} | benign train rows {len(Xb_train_rows)}")

    # malware snapshots (full boundaries, per family) -- read once
    print("Malware cumulative snapshots per family...")
    mw = {}
    for fam in FAMILIES:
        files = sorted(glob.glob(os.path.join(DATA, fam, "**", "recording_filtered.parquet"), recursive=True))
        procs = [s for f in files for s in malware_snapshots(f)]
        mw[fam] = procs
        print(f"  {fam:11s} procs={len(procs)}")

    # LOFO
    rows, fold_imp = [], {}
    for fam in FAMILIES:
        train_mw = [s for o in FAMILIES if o != fam for s in mw[o]]
        Xpos = sample_rows(train_mw, TRAIN_SNAPS_PER_PROC)
        X_tr = np.vstack([Xpos, Xb_train_rows])
        y_tr = np.concatenate([np.ones(len(Xpos)), np.zeros(len(Xb_train_rows))])
        rf = RandomForestClassifier(n_estimators=300, max_depth=None,
                                    class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        ip = list(rf.classes_).index(1)
        joblib.dump(rf, os.path.join(model_dir, f"rf_stream_holdout_{fam}.joblib"))
        fold_imp[fam] = {k: round(float(v), 4) for k, v in zip(FEATURES, rf.feature_importances_)}

        # calibrate threshold to this fold's uLSTM benign FAR (benign proc alarms if any chunk >= thr)
        far_t = max(uref[fam]["FAR"], 1e-4)
        bmax = np.array([rf.predict_proba(X)[:, ip].max() if len(X) else 0.0 for X in benX])
        thr = float(np.quantile(bmax, 1.0 - far_t))
        far_actual = float((bmax >= thr).mean())

        # test malware: first chunk >= thr -> MBD (cum write KB)
        mbds, det = [], 0
        for X, cumkb in mw[fam]:
            p = rf.predict_proba(X)[:, ip]
            hit = np.where(p >= thr)[0]
            if len(hit):
                det += 1; mbds.append(float(cumkb[hit[0]]))
        n_mw = len(mw[fam])
        mdr = 100.0 * (1 - det / n_mw) if n_mw else 0.0
        mbd3 = float(np.percentile(mbds, 75)) if mbds else None
        rows.append({
            "family": fam, "n_mal": n_mw, "far_target": round(far_t * 100, 2),
            "far_actual": round(far_actual * 100, 2), "threshold": round(thr, 4),
            "rf_MBD3_KB": (round(mbd3, 1) if mbd3 is not None else None), "rf_MDR": round(mdr, 2),
            "ulstm_MBD3_KB": uref[fam]["MBD3_KB"], "ulstm_MDR": round(uref[fam]["MDR"], 2),
            "n_detected": det,
        })
        mb = f"{mbd3:.1f}" if mbd3 is not None else "n/a"
        um = uref[fam]["MBD3_KB"]; um = f"{um:.1f}" if isinstance(um, (int, float)) else "n/a"
        print(f"  {fam:11s} FAR~{far_t*100:.2f}% | RF MBD3={mb} KB MDR={mdr:.1f}% | uLSTM MBD3={um} KB MDR={uref[fam]['MDR']:.1f}%")

    # final deployable streaming model (all 14 families + benign, no holdout)
    Xpos_all = sample_rows([s for o in FAMILIES for s in mw[o]], TRAIN_SNAPS_PER_PROC)
    Xtr = np.vstack([Xpos_all, Xb_train_rows])
    ytr = np.concatenate([np.ones(len(Xpos_all)), np.zeros(len(Xb_train_rows))])
    rf_final = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced",
                                      random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    joblib.dump(rf_final, os.path.join(model_dir, "rf_stream_final_all_families.joblib"))
    json.dump({"feature_names": FEATURES, "n_features": len(FEATURES), "chunk": CHUNK,
               "unit": "cumulative per-chunk(100) snapshot; build with cumulative_snapshots() in "
                       "ML_Pipeline/evaluation/baseline_streaming.py (one row per chunk boundary)",
               "label": "1 = ransomware", "usage": "stream a process: predict_proba per chunk row; alert at "
                        "first row with prob>=thr; MBD = cumulative WRITE bytes at that chunk",
               "models": {"rf_stream_final_all_families.joblib": "RF on all 14 families + benign",
                          "rf_stream_holdout_<F>.joblib": "LOFO fold: family F held out"}},
              open(os.path.join(model_dir, "MODEL_SCHEMA.json"), "w", encoding="utf-8"), indent=2)
    print(f"Saved 14 holdout + final streaming RF + schema to {model_dir}")

    # aggregate (over families with a defined MBD3 in both)
    def med(key, src):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(float(np.median(vals)), 1) if vals else None
    agg = {
        "rf_MBD3_KB_median": med("rf_MBD3_KB", rows),
        "ulstm_MBD3_KB_median": med("ulstm_MBD3_KB", rows),
        "rf_MDR_mean": round(float(np.mean([r["rf_MDR"] for r in rows])), 2),
        "ulstm_MDR_mean": round(float(np.mean([r["ulstm_MDR"] for r in rows])), 2),
    }
    json.dump({"_meta": {
        "experiment": "streaming cumulative-feature RF, MBD3/MDR vs uLSTM (CLEAR-faithful early-detection test)",
        "chunk": CHUNK, "features": FEATURES, "seed": SEED, "benign_cap": BENIGN_CAP,
        "operating_point": "per-fold RF threshold calibrated so benign per-process FAR == that fold's "
                           "uLSTM benign FAR (FP/(FP+TN) from lofo_merged); MBD3 thus compared at matched FAR.",
        "mbd3_def": "P75 of cumulative WRITE KB at first chunk with cumulative RF prob>=thr (matches Table 4.6).",
        "caveat": "uLSTM MBD3_KB from lofo_merged is at threshold 0.30; RF MBD3 at matched benign FAR. "
                  "Cumulative features give RF the same info horizon as the stateful uLSTM (generous to RF).",
    }, "per_family": rows, "aggregate": agg,
        "rf_feature_importances_per_fold": fold_imp,
        "models_dir": os.path.relpath(model_dir, ROOT)},
        open(os.path.join(out_bench, "streaming_baseline_rf.json"), "w", encoding="utf-8"), indent=2)

    with open(os.path.join(out_ch4, "table_streaming_baseline_mbd3.md"), "w", encoding="utf-8") as f:
        f.write("**Streaming aggregate-feature RF vs micro-LSTM - early detection (MBD3) under LOFO.**\n\n")
        f.write("Cumulative-feature RF emitting a decision every 100 events (CLEAR's RF is per-chunk). "
                "Per fold the RF threshold is calibrated so the benign per-process false-alarm rate matches "
                "that fold's prototype benign FAR, so MBD3 is compared at a matched operating point. "
                "MBD3 = P75 of cumulative WRITE KB at first detection (same definition as Table 4.6); "
                "prototype MBD3 carried from Table 4.6 (threshold 0.30).\n\n")
        f.write("| Family | n_mal | FAR | RF MBD3 (KB) | RF MDR | uLSTM MBD3 (KB) | uLSTM MDR |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|\n")
        for r in rows:
            rm = f"{r['rf_MBD3_KB']:.1f}" if r["rf_MBD3_KB"] is not None else "n/a"
            um = f"{r['ulstm_MBD3_KB']:.1f}" if isinstance(r["ulstm_MBD3_KB"], (int, float)) else "n/a"
            f.write(f"| {r['family']} | {r['n_mal']} | {r['far_actual']:.2f}% | {rm} | "
                    f"{r['rf_MDR']:.1f}% | {um} | {r['ulstm_MDR']:.1f}% |\n")
        f.write(f"| **Median/Mean** | | | **{agg['rf_MBD3_KB_median']}** | **{agg['rf_MDR_mean']}%** | "
                f"**{agg['ulstm_MBD3_KB_median']}** | **{agg['ulstm_MDR_mean']}%** |\n")

    pd.DataFrame(rows).to_csv(os.path.join(out_ch4, "table_streaming_baseline_mbd3.csv"), index=False)
    print(f"\nMedian MBD3: RF {agg['rf_MBD3_KB_median']} KB | uLSTM {agg['ulstm_MBD3_KB_median']} KB")
    print(f"Mean MDR: RF {agg['rf_MDR_mean']}% | uLSTM {agg['ulstm_MDR_mean']}%")
    print(f"Wrote table_streaming_baseline_mbd3.{{md,csv}} + streaming_baseline_rf.json   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
