"""Prove WHICH token field carries Guunra's surviving signal under no-aux.

Context: under the no-aux ablation the auxiliary 3 bits (RENAME/WaR/RaR) are zeroed,
and opcode_q = min(model_opcode, 1) clips RENAME(5) -> 1 (== WRITE). So rename-ness is
GONE from the token stream, yet the no-aux uLSTM still detects Guunra at MDR 0% / AUC 1.0.
Hypothesis: the surviving discriminator is the size/offset/volume fingerprint, not rename.

This script isolates the responsible field WITHOUT GPU retraining, two ways:
  (A) single-field separability AUC  (Guunra vs benign, one field at a time)
  (B) histogram LogReg ablation       (flatten one field, watch AUC move)

It is a token-space separability test (linear), not the uLSTM itself; it proves the
*information* lives in a given field. delta_t is excluded (conservative) for simplicity.

Usage: uv run python Data_preproc/probe_guunra_noaux_fingerprint.py
"""
import glob, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "inference")
from tokenizer import remap_opcode  # noqa

SEED = 42
MIN_EVENTS = 5
N_BENIGN_PARQUETS = 45
COLS = ["OpCode", "Offset (Bytes)", "Size (Bytes)", "Label", "Process ID"]
rng = np.random.default_rng(SEED)


def fields(op_raw, size, offset):
    """Vectorised no-aux token fields."""
    model_op = np.array([remap_opcode(int(o)) for o in np.unique(op_raw)])
    remap = {int(o): remap_opcode(int(o)) for o in np.unique(op_raw)}
    mop = np.array([remap[int(o)] for o in op_raw])
    opcode_q = np.minimum(mop, 1)                                    # READ=0 else 1
    size_q = np.minimum(np.floor(np.log2(size.astype(float) + 1.0)), 15).astype(int)
    pages = (offset.astype(np.int64) // 4096)
    off_bucket = (((pages >> 2) & 0xF) << 2 | (pages & 0x3)).astype(int)  # 0..63
    return opcode_q, size_q, off_bucket


def proc_feature(opcode_q, size_q, off_bucket, drop=None):
    """96-dim normalised histogram: (opcode_q x size_q)=32  +  off_bucket=64."""
    o = np.zeros_like(opcode_q) if drop == "opcode" else opcode_q
    s = np.zeros_like(size_q) if drop == "size" else size_q
    b = np.zeros_like(off_bucket) if drop == "offset" else off_bucket
    h1 = np.bincount(o * 16 + s, minlength=32)[:32]
    h2 = np.bincount(b, minlength=64)[:64]
    v = np.concatenate([h1, h2]).astype(float)
    return v / max(v.sum(), 1)


def scalar_feats(opcode_q, size_q, off_bucket):
    return {
        "mean_size_q": float(size_q.mean()),
        "frac_offset0": float((off_bucket == 0).mean()),
        "frac_opcode1": float((opcode_q == 1).mean()),
        "log_volume": float(np.log10(len(opcode_q))),
    }


def collect(parquets, want_label):
    """Yield per-process (fields, scalar dict) for Label==want_label processes."""
    out = []
    for f in parquets:
        df = pd.read_parquet(f, columns=COLS)
        for pid, idx in df.groupby("Process ID").indices.items():
            sub = df.iloc[idx]
            lab = int(sub["Label"].max())
            if lab != want_label or len(sub) < MIN_EVENTS:
                continue
            oq, sq, ob = fields(sub["OpCode"].values,
                                sub["Size (Bytes)"].values,
                                sub["Offset (Bytes)"].values)
            out.append((oq, sq, ob))
    return out


def main():
    gfiles = sorted(glob.glob("dataset_final_for_ai/Guunra/**/recording_filtered.parquet", recursive=True))
    bfiles = sorted(glob.glob("dataset_final_for_ai/Benign_Only/**/*.parquet", recursive=True))[:N_BENIGN_PARQUETS]
    print(f"Guunra recordings={len(gfiles)}  benign parquets={len(bfiles)}")

    guunra = collect(gfiles, want_label=1)
    benign_all = collect(bfiles, want_label=0)
    # subsample benign for a stable, non-degenerate classifier (extreme imbalance
    # otherwise makes the LogReg CV in part B unreliable). AUC in part A uses full pool.
    N_BENIGN = 1500
    sel = rng.choice(len(benign_all), size=min(N_BENIGN, len(benign_all)), replace=False)
    benign = [benign_all[i] for i in sel]
    print(f"Guunra procs={len(guunra)}  benign procs={len(benign_all)} (part B uses {len(benign)} balanced sample)")

    # (A) single-field separability AUC — full benign pool (AUC is imbalance-robust)
    procs_A = guunra + benign_all
    yA = np.array([1] * len(guunra) + [0] * len(benign_all))
    print(f"\n(A) Single-field separability AUC (Guunra={len(guunra)} vs benign={len(benign_all)}):")
    sc = [scalar_feats(*p) for p in procs_A]
    for name in ["mean_size_q", "frac_offset0", "frac_opcode1", "log_volume"]:
        x = np.array([s[name] for s in sc])
        auc = roc_auc_score(yA, x)
        auc = max(auc, 1 - auc)  # direction-agnostic separability
        print(f"   {name:14s} AUC = {auc:.4f}")

    # (B) histogram LogReg ablation — balanced benign sample for a stable classifier
    procs = guunra + benign
    y = np.array([1] * len(guunra) + [0] * len(benign))
    print(f"\n(B) No-aux token-histogram LogReg AUC (5-fold CV, n_benign={len(benign)}), flatten one field:")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for drop in [None, "size", "offset", "opcode"]:
        X = np.array([proc_feature(*p, drop=drop) for p in procs])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean()
        tag = "full no-aux" if drop is None else f"flatten {drop}"
        print(f"   {tag:16s} AUC = {auc:.4f}")

    print("\nReading: the field whose REMOVAL drops AUC most is the load-bearing one.")


if __name__ == "__main__":
    main()
