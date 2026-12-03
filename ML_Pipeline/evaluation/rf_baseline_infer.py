"""Load a saved RF baseline model and run inference on a recording -- for testing /
comparison against the micro-LSTM.

Two model families (auto-detected from n_features_in_):
  - whole-process RF (22 features, results/bench/rf_models/learned/): one prob per process.
  - streaming RF      (15 features, results/bench/rf_models/streaming/): per-100-event-chunk
    prob; reports first-detection chunk and MBD (cumulative WRITE KB at detection), directly
    comparable to the prototype's per-chunk replay + Table 4.6 MBD3.

Feature extraction reuses the exact code that trained the models (proc_features /
cumulative_snapshots), so the inference path matches training.

Examples:
  # whole-process: score every process in a recording with the final RF
  uv run python ML_Pipeline/evaluation/rf_baseline_infer.py \
      --model results/bench/rf_models/learned/rf_final_all_families.joblib \
      --parquet dataset_final_for_ai/SougoLock/RUN_.../recording_filtered.parquet

  # streaming: per-chunk detection + MBD for the malware PID (compare to uLSTM replay)
  uv run python ML_Pipeline/evaluation/rf_baseline_infer.py \
      --model results/bench/rf_models/streaming/rf_stream_final_all_families.joblib \
      --parquet <recording.parquet> --threshold 0.5
"""
from __future__ import annotations
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline_learned as BL          # noqa: E402
import baseline_streaming as BS        # noqa: E402


def infer_whole(model, df, only_malware=False):
    df = df.sort_values(["Process ID", "Timestamp"], kind="stable")
    ip = list(model.classes_).index(1)
    out = []
    for pid, idx in df.groupby("Process ID", sort=False).indices.items():
        g = df.iloc[np.asarray(idx)]
        feats = BL.proc_features(g)
        if not feats:
            continue
        f = feats[0]
        if only_malware and f["label"] != 1:
            continue
        prob = float(model.predict_proba(BL.to_matrix([f]))[0, ip])
        out.append({"pid": int(pid), "label": f["label"], "n_events": f["n"], "rf_prob": round(prob, 4)})
    return sorted(out, key=lambda r: -r["rf_prob"])


def infer_stream(model, df, threshold):
    df = df.sort_values(["Process ID", "Timestamp"], kind="stable")
    ip = list(model.classes_).index(1)
    out = []
    for pid, idx in df.groupby("Process ID", sort=False).indices.items():
        g = df.iloc[np.asarray(idx)]
        if len(g) < BS.MIN_EVENTS:
            continue
        X, cumkb = BS.cumulative_snapshots(g)
        probs = model.predict_proba(X)[:, ip]
        hit = np.where(probs >= threshold)[0]
        lab = int(g["Label"].max())
        out.append({"pid": int(pid), "label": lab, "n_chunks": int(len(X)),
                    "max_prob": round(float(probs.max()), 4),
                    "detect_chunk": (int(hit[0]) if len(hit) else None),
                    "MBD_KB": (round(float(cumkb[hit[0]]), 1) if len(hit) else None)})
    return sorted(out, key=lambda r: -r["max_prob"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--threshold", type=float, default=0.5, help="streaming alert threshold")
    ap.add_argument("--only-malware", action="store_true", help="whole-process: show Label==1 procs only")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    model = joblib.load(args.model)
    try:
        model.n_jobs = 1            # avoid joblib worker spawn/warnings on tiny inference batches
    except Exception:
        pass
    nfeat = getattr(model, "n_features_in_", None)
    mode = "stream" if nfeat == len(BS.FEATURES) else "whole"
    cols = BS.COLS if mode == "stream" else BL.COLS
    df = pd.read_parquet(args.parquet, columns=cols)
    if args.only_malware:                       # focus on the Label==1 processes (fast)
        mal = pd.unique(df.loc[df["Label"] == 1, "Process ID"])
        df = df[df["Process ID"].isin(mal)]
    print(f"model={os.path.basename(args.model)} | n_features={nfeat} -> mode={mode} | "
          f"rows={len(df)} pids={df['Process ID'].nunique()}")

    if mode == "whole":
        res = infer_whole(model, df, only_malware=args.only_malware)
        print(f"\n{'PID':>8} {'label':>5} {'events':>8} {'RF_prob':>8}")
        for r in res[:args.top]:
            print(f"{r['pid']:>8} {r['label']:>5} {r['n_events']:>8} {r['rf_prob']:>8.4f}")
    else:
        res = infer_stream(model, df, args.threshold)
        print(f"\n(threshold={args.threshold})  {'PID':>8} {'label':>5} {'chunks':>7} {'maxP':>6} {'detect@chunk':>12} {'MBD_KB':>10}")
        for r in res[:args.top]:
            dc = r["detect_chunk"] if r["detect_chunk"] is not None else "-"
            mb = f"{r['MBD_KB']:.1f}" if r["MBD_KB"] is not None else "miss"
            print(f"{'':>0}          {r['pid']:>8} {r['label']:>5} {r['n_chunks']:>7} {r['max_prob']:>6.3f} {str(dc):>12} {mb:>10}")
        det = [r for r in res if r["label"] == 1 and r["detect_chunk"] is not None]
        if det:
            print(f"\nmalware detected: {len(det)} | median MBD = {np.median([r['MBD_KB'] for r in det]):.1f} KB "
                  f"| P75 (MBD3) = {np.percentile([r['MBD_KB'] for r in det], 75):.1f} KB")


if __name__ == "__main__":
    main()
