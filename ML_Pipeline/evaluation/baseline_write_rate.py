"""Non-learned write-volume / write-rate baseline vs the micro-LSTM (peer-review P1-#8).

Answers the "why not just a write-rate threshold?" question by evaluating a simple
non-learned detector on the same 14 leave-one-family-out (LOFO) structure and
reporting per-family + aggregate AUC and MDR, directly comparable to Table 4.4.

The eBPF sensor records (opcode, offset, size, timestamp, path) but NOT the written
bytes, so a content-entropy baseline is impossible. The feasible non-learned signal
over the same stream is write VOLUME (cumulative WRITE bytes per process) and write
RATE (WRITE bytes / active second). Both are computed here; AUC is reported for each.

Process definitions (kept comparable to lofo_pipeline):
  - WRITE opcode = 1 (READ = 2, RENAME = 5), verified in the merged parquets.
  - A malware process = the Label==1 PID inside each family RUN's recording_filtered.parquet
    (one malware process per filtered recording — matches the per-family TP+FN counts).
  - The benign pool = every Label==0 process across the 188 Benign_Only recordings.
  - min_events >= 5 filter applied to both classes (same as the LOFO pre-filter).

Per held-out family F: positives = F's malware processes; negatives = the full benign
pool. AUC is threshold-free (apples-to-apples with Table 4.4). MDR is also reported at a
matched low-FAR operating point (benign FPR <= 1%) so a single-number miss-rate exists.

Usage:   uv run python ML_Pipeline/evaluation/baseline_write_rate.py
Outputs: results/ch4/table_baseline_comparison.{md,csv}
         results/bench/baseline_write_rate.json
"""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "dataset_final_for_ai")
LOFO_DIR = os.path.join(ROOT, "ML_Pipeline", "logs", "lofo_merged")
WRITE_OP = 1
MIN_EVENTS = 5
FPR_TARGET = 0.01          # benign FPR operating point for the MDR column
COLS = ["OpCode", "Size (Bytes)", "Label", "Process ID", "Timestamp"]
FAMILIES = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
            "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
            "Sodinokibi", "SougoLock"]


def proc_features(df):
    """Per-PID write features for one recording. Returns list of dicts."""
    out = []
    is_w = df["OpCode"].values == WRITE_OP
    sz = df["Size (Bytes)"].values
    ts = df["Timestamp"].values
    for pid, idx in df.groupby("Process ID").indices.items():
        idx = np.asarray(idx)
        if len(idx) < MIN_EVENTS:
            continue
        wmask = is_w[idx]
        wbytes = float(sz[idx][wmask].sum())
        t = ts[idx]
        dur = float(t.max() - t.min())
        wrate = wbytes / dur if dur > 0 else wbytes
        lab = int(df["Label"].values[idx].max())
        out.append({"pid": int(pid), "label": lab, "n": int(len(idx)),
                    "write_bytes": wbytes, "write_rate": wrate})
    return out


def build_benign():
    feats = []
    files = sorted(glob.glob(os.path.join(DATA, "Benign_Only", "**", "*.parquet"), recursive=True))
    for i, f in enumerate(files):
        df = pd.read_parquet(f, columns=COLS)
        for p in proc_features(df):
            if p["label"] == 0:
                feats.append((p["write_bytes"], p["write_rate"]))
        if (i + 1) % 40 == 0:
            print(f"  benign {i+1}/{len(files)} parquets, {len(feats)} procs")
    print(f"  benign pool: {len(feats)} processes from {len(files)} recordings")
    return np.array([b[0] for b in feats]), np.array([b[1] for b in feats])


def build_malware(family):
    vols, rates = [], []
    files = sorted(glob.glob(os.path.join(DATA, family, "**", "recording_filtered.parquet"), recursive=True))
    for f in files:
        df = pd.read_parquet(f, columns=COLS)
        for p in proc_features(df):
            if p["label"] == 1:
                vols.append(p["write_bytes"]); rates.append(p["write_rate"])
    return np.array(vols), np.array(rates)


def mdr_at_fpr(pos_scores, neg_scores, fpr_target):
    """Lowest miss-rate achievable with benign FPR <= fpr_target (higher score = more malicious)."""
    thr = np.quantile(neg_scores, 1.0 - fpr_target)          # benign (1-fpr) quantile
    detected = pos_scores >= thr
    mdr = float(1.0 - detected.mean())
    fpr = float((neg_scores >= thr).mean())
    return mdr * 100.0, fpr * 100.0


def auc(pos, neg):
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    return float(roc_auc_score(y, s))


def main():
    # micro-LSTM reference (AUC + MDR) from the LOFO logs
    ulstm = {}
    for fam in FAMILIES:
        d = json.load(open(os.path.join(LOFO_DIR, f"{fam}.json"), encoding="utf-8"))
        ulstm[fam] = {"AUC": d["metrics"]["AUC"], "MDR": d["metrics"]["MDR"]}

    print("Building benign pool...")
    bvol, brate = build_benign()

    rows = []
    print("Per-family baseline...")
    for fam in FAMILIES:
        mvol, mrate = build_malware(fam)
        auc_vol = auc(mvol, bvol)
        auc_rate = auc(mrate, brate)
        mdr_vol, fpr_vol = mdr_at_fpr(mvol, bvol, FPR_TARGET)
        best_auc = max(auc_vol, auc_rate)
        rows.append({
            "family": fam, "n_malware": int(len(mvol)),
            "baseline_AUC_volume": round(auc_vol, 4),
            "baseline_AUC_rate": round(auc_rate, 4),
            "baseline_AUC_best": round(best_auc, 4),
            "baseline_MDR_volume_at_1pctFPR": round(mdr_vol, 2),
            "ulstm_AUC": round(ulstm[fam]["AUC"], 4),
            "ulstm_MDR": round(ulstm[fam]["MDR"], 2),
            "AUC_delta_ulstm_minus_baseline": round(ulstm[fam]["AUC"] - best_auc, 4),
        })
        print(f"  {fam:11s} baseline AUC vol/rate={auc_vol:.3f}/{auc_rate:.3f}  "
              f"uLSTM AUC={ulstm[fam]['AUC']:.3f}  (delta {ulstm[fam]['AUC']-best_auc:+.3f})")

    agg = {
        "mean_baseline_AUC_volume": round(float(np.mean([r["baseline_AUC_volume"] for r in rows])), 4),
        "mean_baseline_AUC_rate": round(float(np.mean([r["baseline_AUC_rate"] for r in rows])), 4),
        "mean_baseline_AUC_best": round(float(np.mean([r["baseline_AUC_best"] for r in rows])), 4),
        "mean_ulstm_AUC": round(float(np.mean([r["ulstm_AUC"] for r in rows])), 4),
        "mean_baseline_MDR_volume_at_1pctFPR": round(float(np.mean([r["baseline_MDR_volume_at_1pctFPR"] for r in rows])), 2),
        "mean_ulstm_MDR": round(float(np.mean([r["ulstm_MDR"] for r in rows])), 2),
    }

    # write JSON
    os.makedirs(os.path.join(ROOT, "results", "bench"), exist_ok=True)
    json.dump({"_meta": {
        "baseline": "non-learned write-volume / write-rate per process",
        "write_opcode": WRITE_OP, "min_events": MIN_EVENTS, "fpr_target": FPR_TARGET,
        "benign_pool": "all Label==0 processes across 188 Benign_Only recordings (no cap)",
        "note": "AUC is threshold-free and directly comparable to Table 4.4; MDR at benign FPR<=1%. "
                "entropy baseline impossible (sensor records no content bytes).",
    }, "per_family": rows, "aggregate": agg},
        open(os.path.join(ROOT, "results", "bench", "baseline_write_rate.json"), "w", encoding="utf-8"), indent=2)

    # write markdown + csv
    out_md = os.path.join(ROOT, "results", "ch4", "table_baseline_comparison.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("**Table 4.I — Non-learned write-volume/rate baseline vs micro-LSTM (LOFO).**\n\n")
        f.write("AUC is threshold-free (directly comparable to Table 4.4). Baseline AUC = best of "
                "write-volume and write-rate per process. MDR shown at benign FPR <= 1%. Benign pool = "
                "all Label==0 processes across the 188 Benign_Only recordings. An entropy baseline is "
                "impossible: the sensor records event metadata, not written bytes.\n\n")
        f.write("| Family | n_mal | Baseline AUC (vol/rate) | uLSTM AUC | AUC gain (uLSTM-base) | Baseline MDR @1%FPR | uLSTM MDR |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|\n")
        for r in rows:
            f.write(f"| {r['family']} | {r['n_malware']} | "
                    f"{r['baseline_AUC_volume']:.3f} / {r['baseline_AUC_rate']:.3f} | "
                    f"{r['ulstm_AUC']:.4f} | {r['AUC_delta_ulstm_minus_baseline']:+.4f} | "
                    f"{r['baseline_MDR_volume_at_1pctFPR']:.1f}% | {r['ulstm_MDR']:.1f}% |\n")
        f.write(f"| **Mean** | | **{agg['mean_baseline_AUC_best']:.4f}** (best) | "
                f"**{agg['mean_ulstm_AUC']:.4f}** | "
                f"**{agg['mean_ulstm_AUC']-agg['mean_baseline_AUC_best']:+.4f}** | "
                f"**{agg['mean_baseline_MDR_volume_at_1pctFPR']:.1f}%** | **{agg['mean_ulstm_MDR']:.1f}%** |\n")

    out_csv = os.path.join(ROOT, "results", "ch4", "table_baseline_comparison.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print("\nAGGREGATE:")
    print(f"  baseline mean AUC (best of vol/rate): {agg['mean_baseline_AUC_best']:.4f}")
    print(f"  uLSTM    mean AUC                   : {agg['mean_ulstm_AUC']:.4f}")
    print(f"  baseline mean MDR @1%FPR            : {agg['mean_baseline_MDR_volume_at_1pctFPR']:.1f}%")
    print(f"  uLSTM    mean MDR                   : {agg['mean_ulstm_MDR']:.1f}%")
    print(f"\nWrote results/ch4/table_baseline_comparison.{{md,csv}} + results/bench/baseline_write_rate.json")


if __name__ == "__main__":
    main()
