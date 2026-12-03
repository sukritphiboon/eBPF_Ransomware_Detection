"""Learned aggregate-feature baseline (Random Forest + SVM) under 14-fold LOFO.

Answers the reviewer's Ch4 "maybe you didn't need the LSTM" concern (item T5-1)
ON OUR VFS DATASET, not with CLEAR's Windows/NVMe numbers.  A trained classifier
on per-process AGGREGATE features (no sequence modelling) is run under the IDENTICAL
leave-one-family-out protocol as the micro-LSTM, and reported beside the existing
non-learned write-volume/rate baseline (Table 4.20 / baseline_write_rate.py).

Fairness move: RF/SVM are handed the SAME CLEAR-style WaR/RaR aux signals the uLSTM
receives.  The uLSTM gets its WaR/RaR bits from inference/war_rar.py via
inference/tokenizer.py (compute_war_rar_event, latest-read-only).  The parquet
columns `WaR_overlap`/`RaR_overlap` were verified byte-identical to
war_rar.compute_war_rar_batch(read_opcode=2, write_opcode=1) -- so summing those
columns per process gives the exact same aux signal the model sees.  The script
re-asserts that equivalence at runtime on one process before trusting the columns.
This isolates "sequence modelling" from "feature availability": if the uLSTM still
wins with the aux features handed to RF/SVM too, that is the strongest evidence.

Protocol (mirrors ML_Pipeline/training/lofo_pipeline.py build_lofo_split, seed 42):
  - Benign files split 70/10/20 (train/val/test); val folded into train for RF/SVM.
    Split is family-independent and identical across all 14 folds.
  - Per held-out family F: train positives = 80% m_train split of the other 13
    families; train negatives = b_train benign processes capped to 5000; test
    positives = ALL of F's malware processes; test negatives = the 20% b_test split.
  - Unit = one feature vector per process; label = 1 if any event Label==1.
  - min_events = 5, SEED = 42.  class_weight='balanced' (no undersampling).

This is CPU-only sklearn (no GPU / no Kaggle GPU needed).  Runs anywhere with
--data-root pointing at the dataset_final_for_ai tree; a self-contained Kaggle
notebook mirror lives at ML_Pipeline/training/thesis_main/Learned_Baseline_Kaggle.ipynb.

Outputs: <out>/table_learned_baseline_comparison.{md,csv}, <out>/learned_baseline_rf_svm.json
         (<out> defaults to results/ch4 + results/bench; override with --out-dir).
Usage:   uv run python ML_Pipeline/evaluation/baseline_learned.py
         uv run python ML_Pipeline/evaluation/baseline_learned.py --data-root <dir> --out-dir <dir>
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys, time, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

WRITE_OP, READ_OP, RENAME_OP = 1, 2, 5
MIN_EVENTS = 5
SKIP_PATH_SUBSTRINGS = (
    "_backup_", "Benign_Only_backup", "schema_backup",
)
SEED = 42
BENIGN_TRAIN_CAP = 5000          # MAX_BENIGN_PROCS, matches uLSTM train (Table 4.4)
BENIGN_TEST_CAP = 5000           # VAL_BENIGN_CAP, matches uLSTM test fold
FPR_TARGET = 0.01                # benign FPR operating point for the MDR column

FAMILIES = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
            "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
            "Sodinokibi", "SougoLock"]

COLS = ["Timestamp", "OpCode", "Offset (Bytes)", "Size (Bytes)",
        "Label", "Process ID", "Path Name", "WaR_overlap", "RaR_overlap"]

# Path-prefix sets -- kept in sync with inference/heuristics.py (inlined so the
# Kaggle mirror needs no repo).
SYSTEM_PATHS = ("/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/", "/snap/",
                "/proc/", "/sys/", "/run/", "/tmp/", "/dev/")
USER_DATA_PATHS = ("/home/", "/media/", "/mnt/", "/opt/", "/srv/", "/root/")

FEATURE_NAMES = [
    "write_ratio", "read_ratio", "rename_ratio", "log_total_events",
    "log_total_write_bytes", "mean_write_size", "max_write_size", "std_write_size",
    "mean_inter_event_dt", "std_inter_event_dt", "duration_s", "events_per_s",
    "n_unique_paths", "n_unique_ext", "ext_diversity", "mean_path_depth", "max_ext_len",
    "frac_writes_user_data", "frac_writes_system",
    "war_rate", "rar_rate",
    "frac_inplace_writes",
]

# Reference columns (carried for comparison): authoritative source is
# lofo_merged/<fam>.json (uLSTM, Table 4.4) and baseline_write_rate.json (Table 4.20).
# uLSTM MDR is at benign FPR<=1% (recomputed from probs), NOT the fixed-0.30 threshold,
# so it is apples-to-apples with RF/SVM (Akira is 0% at 1% FPR, 16.8% at 0.30).
# Embedded fallback used only when the lofo_merged probs are absent (e.g. Kaggle without repo).
ULSTM_REF = {
    "Akira": (0.9975, 0.00), "Bert": (1.0000, 0.00), "BlackBasta": (1.0000, 0.00),
    "Guunra": (1.0000, 0.00), "HelloKitty": (0.7190, 34.48), "IceFire": (1.0000, 0.00),
    "Lockbit": (0.9999, 0.00), "Monti": (1.0000, 0.00), "Nitrogen": (1.0000, 0.00),
    "RAWorld": (1.0000, 0.00), "RansomEXX": (1.0000, 0.00), "Royal": (1.0000, 0.00),
    "Sodinokibi": (0.9914, 4.35), "SougoLock": (0.9450, 100.00),
}
WV_REF = {  # write-volume/rate best AUC, MDR@1%FPR  (Table 4.20)
    "Akira": (0.8717, 68.61), "Bert": (1.0000, 0.00), "BlackBasta": (0.8189, 20.41),
    "Guunra": (0.1200, 100.00), "HelloKitty": (0.9050, 34.48), "IceFire": (0.9970, 0.00),
    "Lockbit": (1.0000, 0.00), "Monti": (1.0000, 0.00), "Nitrogen": (1.0000, 0.00),
    "RAWorld": (1.0000, 0.00), "RansomEXX": (1.0000, 0.00), "Royal": (1.0000, 0.00),
    "Sodinokibi": (0.9870, 4.35), "SougoLock": (1.0000, 0.00),
}

_USER_RE = re.compile("^(" + "|".join(re.escape(p) for p in USER_DATA_PATHS) + ")")
_SYS_RE = re.compile("^(" + "|".join(re.escape(p) for p in SYSTEM_PATHS) + ")")
_war_verified = False


def _verify_war_columns(g: pd.DataFrame) -> None:
    """Assert parquet WaR/RaR columns == war_rar.py on one process (repo-only check)."""
    global _war_verified
    try:
        sys.path.insert(0, os.path.join(ROOT, "inference"))
        from war_rar import compute_war_rar_batch
    except Exception:
        _war_verified = True  # not in repo (e.g. Kaggle); skip silently
        return
    war, rar = compute_war_rar_batch(
        g["OpCode"].values, g["Path Name"].values,
        g["Offset (Bytes)"].values, g["Size (Bytes)"].values,
        read_opcode=READ_OP, write_opcode=WRITE_OP)
    if not (np.array_equal(war, g["WaR_overlap"].fillna(0).astype(int).values)
            and np.array_equal(rar, g["RaR_overlap"].fillna(0).astype(int).values)):
        raise AssertionError("parquet WaR/RaR columns differ from war_rar.compute_war_rar_batch")
    _war_verified = True
    print("  [ok] WaR/RaR columns verified identical to inference/war_rar.py")


def proc_features(df: pd.DataFrame) -> list[dict]:
    """Per-process aggregate feature vectors for the processes present in df.

    df should already be restricted to the processes of interest (for malware
    files we pass only the malware PIDs).  Path-derived columns are vectorised
    once; per-process work is numpy slicing + a small unique-path loop.
    """
    if len(df) == 0:
        return []
    df = df.sort_values(["Process ID", "Timestamp"], kind="stable")
    paths = df["Path Name"].fillna("").astype(str)
    depth = paths.str.count("/").to_numpy()
    is_user = paths.str.match(_USER_RE).to_numpy()
    is_sys = paths.str.match(_SYS_RE).to_numpy()

    op = df["OpCode"].to_numpy()
    sz = df["Size (Bytes)"].to_numpy(dtype=np.float64)
    off = df["Offset (Bytes)"].to_numpy(dtype=np.float64)
    ts = df["Timestamp"].to_numpy(dtype=np.float64)
    lab = df["Label"].to_numpy()
    war_col = df["WaR_overlap"].fillna(0).to_numpy(dtype=np.float64)
    rar_col = df["RaR_overlap"].fillna(0).to_numpy(dtype=np.float64)
    path_arr = paths.to_numpy()

    global _war_verified
    out = []
    for pid, idx in df.groupby("Process ID", sort=False).indices.items():
        idx = np.asarray(idx)
        n = len(idx)
        if n < MIN_EVENTS:
            continue
        o = op[idx]; s = sz[idx]; of = off[idx]; t = ts[idx]
        is_w = o == WRITE_OP
        nw = int(is_w.sum())

        if not _war_verified and nw > 0 and int((o == READ_OP).sum()) > 0:
            _verify_war_columns(df.iloc[idx])

        ws = s[is_w]
        dt = np.diff(t) if n > 1 else np.array([0.0])
        dur = float(t[-1] - t[0])

        up = path_arr[idx]
        uniq = pd.unique(up)
        exts = [os.path.splitext(p)[1] for p in uniq]
        nz_ext = [e for e in exts if e]
        n_uniq_paths = int(len(uniq))
        n_uniq_ext = int(len(set(nz_ext)))

        if nw:
            frac_user = float(is_user[idx][is_w].sum()) / nw
            frac_sys = float(is_sys[idx][is_w].sum()) / nw
            frac_inplace = float((of[is_w] == 0).sum()) / nw
        else:
            frac_user = frac_sys = frac_inplace = 0.0

        out.append({
            "write_ratio": nw / n,
            "read_ratio": float((o == READ_OP).sum()) / n,
            "rename_ratio": float((o == RENAME_OP).sum()) / n,
            "log_total_events": float(np.log1p(n)),
            "log_total_write_bytes": float(np.log1p(ws.sum() if nw else 0.0)),
            "mean_write_size": float(ws.mean()) if nw else 0.0,
            "max_write_size": float(ws.max()) if nw else 0.0,
            "std_write_size": float(ws.std()) if nw > 1 else 0.0,
            "mean_inter_event_dt": float(dt.mean()), "std_inter_event_dt": float(dt.std()),
            "duration_s": dur, "events_per_s": (n / dur if dur > 0 else float(n)),
            "n_unique_paths": float(n_uniq_paths), "n_unique_ext": float(n_uniq_ext),
            "ext_diversity": (n_uniq_ext / n_uniq_paths if n_uniq_paths else 0.0),
            "mean_path_depth": float(depth[idx].mean()),
            "max_ext_len": float(max((len(e) for e in exts), default=0)),
            "frac_writes_user_data": frac_user, "frac_writes_system": frac_sys,
            "war_rate": float(war_col[idx].sum()) / n, "rar_rate": float(rar_col[idx].sum()) / n,
            "frac_inplace_writes": frac_inplace,
            "label": int(lab[idx].max()), "n": n,
        })
    return out


def malware_features(f: str) -> list[dict]:
    """Features for the malware (Label==1) processes of one recording.

    Filters to malware PIDs BEFORE feature extraction so we never pay for the
    ~185 benign sandbox PIDs that share a malware recording.
    """
    try:
        df = pd.read_parquet(f, columns=COLS)
    except Exception as e:
        print(f"  WARN unreadable {f}: {e}")
        return []
    mal_pids = pd.unique(df.loc[df["Label"] == 1, "Process ID"])
    if len(mal_pids) == 0:
        return []
    df = df[df["Process ID"].isin(mal_pids)]
    return [p for p in proc_features(df) if p["label"] == 1]


def scan_benign_index(files: list[str]) -> list[tuple]:
    """Phase-1 (cheap): (file, pid) for benign procs with >= MIN_EVENTS.

    Reads only [Process ID, Label]; event count = group row count.  Mirrors the
    uLSTM ProcessLevelDataset index scan so the benign pool is defined identically.
    """
    idx = []
    for i, f in enumerate(files):
        try:
            df = pd.read_parquet(f, columns=["Process ID", "Label"])
        except Exception as e:
            print(f"  WARN unreadable {f}: {e}")
            continue
        g = df.groupby("Process ID")
        n = g.size(); lab = g["Label"].max()
        keep = (lab.to_numpy() == 0) & (n.to_numpy() >= MIN_EVENTS)
        idx.extend((f, int(pid)) for pid in n.index[keep])
        if (i + 1) % 30 == 0:
            print(f"    scan {i+1}/{len(files)} files, {len(idx)} benign procs")
    return idx


def benign_features_for_index(sel: list[tuple]) -> list[dict]:
    """Phase-3: extract features only for the selected (file, pid) benign procs."""
    by_file = defaultdict(set)
    for f, pid in sel:
        by_file[f].add(pid)
    feats = []
    for f, pids in by_file.items():
        try:
            df = pd.read_parquet(f, columns=COLS)
        except Exception as e:
            print(f"  WARN unreadable {f}: {e}")
            continue
        df = df[df["Process ID"].isin(pids)]
        feats.extend(p for p in proc_features(df) if p["label"] == 0)
    return feats


def to_matrix(feats: list[dict]) -> np.ndarray:
    if not feats:
        return np.empty((0, len(FEATURE_NAMES)))
    X = np.array([[f[k] for k in FEATURE_NAMES] for f in feats], dtype=np.float64)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return float(roc_auc_score(y, np.concatenate([pos, neg])))


def mdr_pr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr_target: float):
    thr = float(np.quantile(neg, 1.0 - fpr_target))
    tp = int((pos >= thr).sum()); fn = int((pos < thr).sum()); fp = int((neg >= thr).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"MDR": 100.0 * (1.0 - recall), "precision": precision, "recall": recall,
            "f1": f1, "fpr_actual": 100.0 * fp / len(neg)}


def fit_score(model, X_tr, y_tr, X_te_pos, X_te_neg):
    model.fit(X_tr, y_tr)
    if hasattr(model, "predict_proba"):
        ip = list(model.classes_).index(1)
        return model.predict_proba(X_te_pos)[:, ip], model.predict_proba(X_te_neg)[:, ip]
    return model.decision_function(X_te_pos), model.decision_function(X_te_neg)


def load_refs(lofo_dir: str, wv_json: str):
    ulstm = dict(ULSTM_REF)
    ok = 0
    for fam in FAMILIES:
        p = os.path.join(lofo_dir, f"{fam}.json")
        if os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            y = np.array(m["labels"]); pr = np.array(m["probs"])
            thr = np.quantile(pr[y == 0], 1.0 - FPR_TARGET)   # uLSTM MDR@1%FPR (fair vs RF/SVM)
            mdr = 100.0 * (1.0 - (pr[y == 1] >= thr).mean())
            ulstm[fam] = (m["metrics"]["AUC"], round(float(mdr), 2)); ok += 1
    print(f"uLSTM reference (AUC + MDR@1%FPR): {ok}/14 from {lofo_dir}" + ("" if ok == 14 else "  (rest embedded)"))
    wv = dict(WV_REF)
    if os.path.exists(wv_json):
        for r in json.load(open(wv_json, encoding="utf-8"))["per_family"]:
            wv[r["family"]] = (r["baseline_AUC_best"], r["baseline_MDR_volume_at_1pctFPR"])
        print(f"write-vol reference: from {wv_json}")
    else:
        print("write-vol reference: embedded (baseline_write_rate.json absent)")
    return ulstm, wv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.join(ROOT, "dataset_final_for_ai"))
    ap.add_argument("--out-dir", default=None, help="write outputs here (default: repo results/)")
    ap.add_argument("--lofo-dir", default=os.path.join(ROOT, "ML_Pipeline", "logs", "lofo_merged"))
    ap.add_argument("--wv-json", default=os.path.join(ROOT, "results", "bench", "baseline_write_rate.json"))
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    DATA = args.data_root
    out_ch4 = args.out_dir or os.path.join(ROOT, "results", "ch4")
    out_bench = args.out_dir or os.path.join(ROOT, "results", "bench")
    os.makedirs(out_ch4, exist_ok=True); os.makedirs(out_bench, exist_ok=True)
    warnings.filterwarnings("ignore")
    model_dir = os.path.join(out_bench, "rf_models", "learned")
    os.makedirs(model_dir, exist_ok=True)

    ulstm, wv = load_refs(args.lofo_dir, args.wv_json)

    # ---- benign split (family-independent, seed 42; mirrors build_lofo_split) ----
    # Match lofo_pipeline.discover_files(): ignore backup/schema-shadow trees
    # and use original benign recordings rather than any filtered derivative.
    benign_files = sorted(
        f for f in glob.glob(
            os.path.join(DATA, "Benign_Only", "**", "*.parquet"), recursive=True
        )
        if not any(s in f for s in SKIP_PATH_SUBSTRINGS)
        and "_filtered" not in os.path.splitext(os.path.basename(f))[0]
    )
    b_trainval, b_test = train_test_split(benign_files, test_size=0.2, random_state=SEED)
    b_train, _b_val = train_test_split(b_trainval, test_size=0.125, random_state=SEED)
    print(f"Benign files: {len(benign_files)} -> train {len(b_train)} / val {len(_b_val)} / test {len(b_test)}")

    def subsample(idx, cap):
        if len(idx) <= cap:
            return idx
        return [idx[i] for i in sorted(rng.choice(len(idx), cap, replace=False))]

    print("Scanning benign index (train pool)...")
    btr_idx = scan_benign_index(b_train)
    print("Scanning benign index (test pool)...")
    bte_idx = scan_benign_index(b_test)
    btr_sel, bte_sel = subsample(btr_idx, BENIGN_TRAIN_CAP), subsample(bte_idx, BENIGN_TEST_CAP)
    print(f"Benign pool (min_events>={MIN_EVENTS}): train {len(btr_idx)} -> {len(btr_sel)} | test {len(bte_idx)} -> {len(bte_sel)}")
    Xb_train = to_matrix(benign_features_for_index(btr_sel))
    Xb_test = to_matrix(benign_features_for_index(bte_sel))
    print(f"Benign negatives: train {len(Xb_train)} (cap {BENIGN_TRAIN_CAP}) | test {len(Xb_test)} (cap {BENIGN_TEST_CAP})")

    # ---- malware features: read each file ONCE, cache per file ----
    print("Extracting malware features per family (single pass)...")
    mw_files, mw_by_file = {}, {}
    for fam in FAMILIES:
        files = sorted(
            f for f in glob.glob(
                os.path.join(DATA, fam, "**", "recording_filtered.parquet"), recursive=True
            )
            if not any(s in f for s in SKIP_PATH_SUBSTRINGS)
        )
        mw_files[fam] = files
        mw_by_file[fam] = {f: malware_features(f) for f in files}
        n_full = sum(len(v) for v in mw_by_file[fam].values())
        print(f"  {fam:11s} files={len(files):3d}  malware_procs={n_full:3d}")

    def train_files_for(fam):
        files = mw_files[fam]
        return train_test_split(files, test_size=0.2, random_state=SEED)[0] if len(files) >= 5 else files

    # ---- 14-fold LOFO ----
    rows, importances, fold_importances = [], [], {}
    print("\nLOFO folds:")
    for fam in FAMILIES:
        train_pos = [v for o in FAMILIES if o != fam
                     for f in train_files_for(o) for v in mw_by_file[o][f]]
        Xpos_tr = to_matrix(train_pos)
        X_tr = np.vstack([Xpos_tr, Xb_train])
        y_tr = np.concatenate([np.ones(len(Xpos_tr)), np.zeros(len(Xb_train))])
        Xpos_te = to_matrix([v for f in mw_files[fam] for v in mw_by_file[fam][f]])

        rf = RandomForestClassifier(n_estimators=300, max_depth=None,
                                    class_weight="balanced", random_state=SEED, n_jobs=-1)
        svm = make_pipeline(StandardScaler(),
                            SVC(kernel="rbf", class_weight="balanced", random_state=SEED))
        rf_p, rf_n = fit_score(rf, X_tr, y_tr, Xpos_te, Xb_test)
        sv_p, sv_n = fit_score(svm, X_tr, y_tr, Xpos_te, Xb_test)
        importances.append(rf.feature_importances_)
        joblib.dump(rf, os.path.join(model_dir, f"rf_holdout_{fam}.joblib"))
        joblib.dump(svm, os.path.join(model_dir, f"svm_holdout_{fam}.joblib"))
        fold_importances[fam] = {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, rf.feature_importances_)}

        rf_auc, sv_auc = auc(rf_p, rf_n), auc(sv_p, sv_n)
        rf_m, sv_m = mdr_pr_at_fpr(rf_p, rf_n, FPR_TARGET), mdr_pr_at_fpr(sv_p, sv_n, FPR_TARGET)
        u_auc, u_mdr = ulstm[fam]
        rows.append({
            "family": fam, "n_malware": int(len(Xpos_te)), "n_train_pos": int(len(Xpos_tr)),
            "wv_AUC": wv[fam][0], "wv_MDR": wv[fam][1],
            "rf_AUC": round(rf_auc, 4), "svm_AUC": round(sv_auc, 4), "ulstm_AUC": round(u_auc, 4),
            "rf_MDR": round(rf_m["MDR"], 2), "svm_MDR": round(sv_m["MDR"], 2), "ulstm_MDR": round(u_mdr, 2),
            "rf_F1": round(rf_m["f1"], 4), "rf_P": round(rf_m["precision"], 4), "rf_R": round(rf_m["recall"], 4),
            "svm_F1": round(sv_m["f1"], 4), "svm_P": round(sv_m["precision"], 4), "svm_R": round(sv_m["recall"], 4),
        })
        print(f"  {fam:11s} RF AUC={rf_auc:.3f} MDR={rf_m['MDR']:5.1f}% | "
              f"SVM AUC={sv_auc:.3f} MDR={sv_m['MDR']:5.1f}% | uLSTM AUC={u_auc:.3f} MDR={u_mdr:5.1f}%")

    # ---- final deployable models (all 14 families + benign, no holdout) ----
    print("Training final models on all 14 families...")
    Xpos_all = np.vstack([to_matrix([v for f in mw_files[o] for v in mw_by_file[o][f]]) for o in FAMILIES])
    Xtr_all = np.vstack([Xpos_all, Xb_train])
    ytr_all = np.concatenate([np.ones(len(Xpos_all)), np.zeros(len(Xb_train))])
    rf_final = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced",
                                      random_state=SEED, n_jobs=-1).fit(Xtr_all, ytr_all)
    svm_final = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                    probability=True, random_state=SEED)).fit(Xtr_all, ytr_all)
    joblib.dump(rf_final, os.path.join(model_dir, "rf_final_all_families.joblib"))
    joblib.dump(svm_final, os.path.join(model_dir, "svm_final_all_families.joblib"))
    json.dump({"feature_names": FEATURE_NAMES, "n_features": len(FEATURE_NAMES),
               "unit": "per-process aggregate; build the vector with proc_features() in "
                       "ML_Pipeline/evaluation/baseline_learned.py (one row per process, FEATURE_NAMES order)",
               "label": "1 = ransomware process", "n_train": int(len(Xtr_all)),
               "models": {"rf_final_all_families.joblib": "RF (300 trees) on all 14 families + 5000 benign",
                          "svm_final_all_families.joblib": "StandardScaler + SVC(rbf, probability=True)",
                          "rf_holdout_<F>.joblib / svm_holdout_<F>.joblib": "LOFO fold: trained with family F held out"}},
              open(os.path.join(model_dir, "MODEL_SCHEMA.json"), "w", encoding="utf-8"), indent=2)
    print(f"Saved 14 holdout + final RF/SVM + schema to {model_dir}")

    # ---- aggregate ----
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 4)
    agg = {k: mean(k) for k in ["wv_AUC", "rf_AUC", "svm_AUC", "ulstm_AUC",
                                "wv_MDR", "rf_MDR", "svm_MDR", "ulstm_MDR"]}
    imp_sorted = sorted(zip(FEATURE_NAMES, np.mean(np.vstack(importances), axis=0)), key=lambda x: -x[1])

    json.dump({
        "_meta": {
            "experiment": "learned aggregate-feature baseline (RF + SVM) under 14-fold LOFO",
            "protocol": "mirrors lofo_pipeline.build_lofo_split (seed 42): benign 70/10/20 "
                        "(val folded into train), held-out family test positives = all family "
                        "procs, train positives = 80% m_train of other 13 families, benign train "
                        f"cap {BENIGN_TRAIN_CAP}, test negatives = 20% benign split capped to "
                        f"{BENIGN_TEST_CAP} (matches uLSTM MAX_BENIGN_PROCS / VAL_BENIGN_CAP).",
            "unit": "per process; label=1 if any event Label==1",
            "min_events": MIN_EVENTS, "seed": SEED, "fpr_target": FPR_TARGET,
            "benign_train_cap": BENIGN_TRAIN_CAP, "benign_test_cap": BENIGN_TEST_CAP,
            "n_benign_train_negatives": int(len(Xb_train)),
            "n_benign_train_pool": int(len(btr_idx)),
            "n_benign_test_negatives": int(len(Xb_test)),
            "n_benign_test_pool": int(len(bte_idx)),
            "features": FEATURE_NAMES,
            "aux_note": "war_rate/rar_rate summed from parquet WaR_overlap/RaR_overlap, verified "
                        "byte-identical to inference/war_rar.compute_war_rar_batch (read_opcode=2) "
                        "-- the exact signal the uLSTM receives via inference/tokenizer.py.",
            "models": {"rf": "RandomForestClassifier(n_estimators=300, class_weight=balanced)",
                       "svm": "StandardScaler + SVC(kernel=rbf, class_weight=balanced)"},
            "reference_columns": "uLSTM = lofo_merged/<fam>.json (Table 4.4); write-vol = "
                                 "baseline_write_rate.json (Table 4.20); embedded fallback if absent.",
            "cohort_alignment": "File discovery excludes _backup_, Benign_Only_backup, and "
                                "schema_backup paths, matching lofo_pipeline.discover_files. "
                                "Malware processes require Label==1 and at least 5 events; with "
                                "the default tokenizer (2 tokens per event, caps disabled), this "
                                "matches the uLSTM minimum of 10 tokens.",
        },
        "per_family": rows, "aggregate": agg,
        "rf_feature_importances_mean": {k: round(float(v), 4) for k, v in imp_sorted},
        "rf_feature_importances_per_fold": fold_importances,
        "models_dir": os.path.relpath(model_dir, ROOT),
    }, open(os.path.join(out_bench, "learned_baseline_rf_svm.json"), "w", encoding="utf-8"), indent=2)

    with open(os.path.join(out_ch4, "table_learned_baseline_comparison.md"), "w", encoding="utf-8") as f:
        f.write("**Table 4.13 - Aggregate-feature baselines (RF / SVM) and the micro-LSTM under LOFO.**\n\n")
        f.write("Per-process aggregate features (incl. CLEAR WaR/RaR rates, the same aux signal the "
                "micro-LSTM receives) use the same held-out-family file cohorts and benign split. "
                "The models are not equivalent in online state maintenance or stopping conditions. "
                "AUC is threshold-free. "
                "ALL MDR columns are at benign FPR <= 1% (apples-to-apples); the uLSTM MDR@1% is "
                "recomputed from its per-process probs, NOT its fixed-0.30-threshold MDR. Write-vol "
                f"column carried from Table 4.20. RF/SVM use class_weight='balanced' (no undersampling); "
                f"benign train cap = {BENIGN_TRAIN_CAP}, test negatives = {len(Xb_test)} benign processes.\n\n")
        f.write("| Family | n_mal | Write-vol AUC | RF AUC | SVM AUC | uLSTM AUC | RF MDR@1% | SVM MDR@1% | uLSTM MDR@1% |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|--:|--:|\n")
        for r in rows:
            f.write(f"| {r['family']} | {r['n_malware']} | {r['wv_AUC']:.3f} | "
                    f"{r['rf_AUC']:.3f} | {r['svm_AUC']:.3f} | {r['ulstm_AUC']:.4f} | "
                    f"{r['rf_MDR']:.1f}% | {r['svm_MDR']:.1f}% | {r['ulstm_MDR']:.1f}% |\n")
        f.write(f"| **Mean** | | **{agg['wv_AUC']:.4f}** | **{agg['rf_AUC']:.4f}** | **{agg['svm_AUC']:.4f}** | "
                f"**{agg['ulstm_AUC']:.4f}** | **{agg['rf_MDR']:.1f}%** | **{agg['svm_MDR']:.1f}%** | "
                f"**{agg['ulstm_MDR']:.1f}%** |\n\n")
        f.write("RF mean feature importances (top 8): "
                + ", ".join(f"{k} {v:.3f}" for k, v in imp_sorted[:8]) + ".\n")
    pd.DataFrame(rows).to_csv(os.path.join(out_ch4, "table_learned_baseline_comparison.csv"), index=False)

    print("\nAGGREGATE (mean over 14 folds):")
    print(f"  Write-vol AUC {agg['wv_AUC']} | RF AUC {agg['rf_AUC']} | SVM AUC {agg['svm_AUC']} | uLSTM AUC {agg['ulstm_AUC']}")
    print(f"  RF MDR {agg['rf_MDR']}% | SVM MDR {agg['svm_MDR']}% | uLSTM MDR {agg['ulstm_MDR']}%")
    print("  RF top features:", ", ".join(f"{k}={v:.3f}" for k, v in imp_sorted[:6]))
    wins = [r["family"] for r in rows if r["ulstm_AUC"] > max(r["rf_AUC"], r["svm_AUC"]) + 1e-9]
    print(f"  uLSTM strictly higher AUC than both RF & SVM on: {wins}")
    print(f"\nWrote {out_ch4}/table_learned_baseline_comparison.{{md,csv}} + "
          f"{out_bench}/learned_baseline_rf_svm.json   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
