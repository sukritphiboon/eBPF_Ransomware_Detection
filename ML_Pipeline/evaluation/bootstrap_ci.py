"""Bootstrap 95% confidence intervals on headline LOFO metrics (no retrain).

Resamples the existing per-process prediction scores from the 14 LOFO fold logs
(ML_Pipeline/logs/lofo_merged/<Family>.json) and the Stage-2 F1 table
(results/bench/f1_after_stage2.json). Closes peer-review item P1-#6
("single-seed / is it stable?") without any model retraining.

Metrics:
  1. Mean per-fold AUC      -> stratified within-fold resampling, recompute each
                               fold AUC, average across the 14 folds.
  2. Pooled per-process MDR -> resample the pooled malware processes (label==1)
                               across all folds; MDR = fraction missed at thr=0.30.
  3. Stage-2 F1 gain        -> paired family-level resampling of (F1_stage1,
                               F1_stage2) over the 14 families (cons + opt).

Method: percentile bootstrap, 2000 resamples, SEED=42.

Usage:
  uv run python ML_Pipeline/evaluation/bootstrap_ci.py
Output:
  results/bench/bootstrap_ci.json
"""
from __future__ import annotations
import json, glob, os
import numpy as np
from sklearn.metrics import roc_auc_score

SEED = 42
N_RESAMPLES = 2000
THRESHOLD = 0.30
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOFO_DIR = os.path.join(ROOT, "ML_Pipeline", "logs", "lofo_merged")
F1_PATH = os.path.join(ROOT, "results", "bench", "f1_after_stage2.json")
OUT_PATH = os.path.join(ROOT, "results", "bench", "bootstrap_ci.json")


def load_folds():
    folds = []
    for fp in sorted(glob.glob(os.path.join(LOFO_DIR, "*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        folds.append({
            "family": d["family"],
            "labels": np.asarray(d["labels"], dtype=int),
            "probs": np.asarray(d["probs"], dtype=float),
            "auc": d["metrics"]["AUC"],
            "tp": d["metrics"]["TP"],
            "fn": d["metrics"]["FN"],
        })
    return folds


def pct_ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def boot_mean_fold_auc(folds, rng):
    """Stratified within-fold resampling preserves class counts -> AUC always defined."""
    # pre-split positive/negative indices per fold
    pos = [np.where(f["labels"] == 1)[0] for f in folds]
    neg = [np.where(f["labels"] == 0)[0] for f in folds]
    point = float(np.mean([f["auc"] for f in folds]))
    draws = np.empty(N_RESAMPLES)
    for b in range(N_RESAMPLES):
        fold_aucs = []
        for f, pi, ni in zip(folds, pos, neg):
            rp = rng.choice(pi, size=len(pi), replace=True)
            rn = rng.choice(ni, size=len(ni), replace=True)
            idx = np.concatenate([rp, rn])
            y = f["labels"][idx]
            p = f["probs"][idx]
            fold_aucs.append(roc_auc_score(y, p))
        draws[b] = np.mean(fold_aucs)
    lo, hi = pct_ci(draws)
    return {"metric": "mean_per_fold_AUC", "point": point, "ci_low": lo, "ci_high": hi,
            "n_resamples": N_RESAMPLES, "seed": SEED,
            "method": "stratified within-fold percentile bootstrap"}


def boot_pooled_mdr(folds, rng):
    """Pool all malware processes; missed = prob < threshold."""
    missed = []
    for f in folds:
        mask = f["labels"] == 1
        missed.append((f["probs"][mask] < THRESHOLD).astype(int))
    missed = np.concatenate(missed)
    n = len(missed)
    point = float(missed.mean())
    draws = np.empty(N_RESAMPLES)
    for b in range(N_RESAMPLES):
        idx = rng.integers(0, n, size=n)
        draws[b] = missed[idx].mean()
    lo, hi = pct_ci(draws)
    return {"metric": "pooled_per_process_MDR", "point": point, "ci_low": lo, "ci_high": hi,
            "n_malware_procs": int(n), "n_missed": int(missed.sum()),
            "n_resamples": N_RESAMPLES, "seed": SEED, "threshold": THRESHOLD,
            "method": "pooled malware-process percentile bootstrap"}


def boot_stage2_gain(rng):
    rows = json.load(open(F1_PATH, encoding="utf-8"))["rows"]
    before = np.array([r["F1_stage1"] for r in rows])
    out = {}
    for key, after_field in [("opt", "F1_stage2_opt"), ("cons", "F1_stage2_cons")]:
        after = np.array([r[after_field] for r in rows])
        gain = after - before
        n = len(rows)
        point_before = float(before.mean())
        point_after = float(after.mean())
        point_gain = float(gain.mean())
        gd = np.empty(N_RESAMPLES)
        for b in range(N_RESAMPLES):
            idx = rng.integers(0, n, size=n)
            gd[b] = gain[idx].mean()
        lo, hi = pct_ci(gd)
        out[key] = {"metric": f"stage2_F1_gain_{key}",
                    "point_before": point_before, "point_after": point_after,
                    "point_gain": point_gain, "gain_ci_low": lo, "gain_ci_high": hi,
                    "n_families": n, "n_resamples": N_RESAMPLES, "seed": SEED,
                    "method": "paired family-level percentile bootstrap"}
    return out


def main():
    folds = load_folds()
    rng = np.random.default_rng(SEED)
    auc = boot_mean_fold_auc(folds, rng)
    mdr = boot_pooled_mdr(folds, rng)
    gain = boot_stage2_gain(rng)

    result = {
        "_meta": {
            "source": "ML_Pipeline/logs/lofo_merged/*.json + results/bench/f1_after_stage2.json",
            "n_folds": len(folds), "n_resamples": N_RESAMPLES, "seed": SEED,
            "ci": "percentile 95% (2.5, 97.5)", "note": "no retrain; resampling of existing scores",
        },
        "mean_per_fold_AUC": auc,
        "pooled_per_process_MDR": mdr,
        "stage2_F1_gain": gain,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    json.dump(result, open(OUT_PATH, "w", encoding="utf-8"), indent=2)

    # console summary
    print(f"AUC (mean per-fold) : {auc['point']:.4f}  95% CI [{auc['ci_low']:.4f}, {auc['ci_high']:.4f}]")
    print(f"MDR (pooled proc)   : {mdr['point']*100:.2f}%  95% CI [{mdr['ci_low']*100:.2f}%, {mdr['ci_high']*100:.2f}%]  (n={mdr['n_malware_procs']})")
    for key in ("opt", "cons"):
        g = gain[key]
        print(f"Stage-2 F1 gain [{key}]: {g['point_before']:.4f} -> {g['point_after']:.4f}  "
              f"(gain {g['point_gain']:+.4f}  95% CI [{g['gain_ci_low']:+.4f}, {g['gain_ci_high']:+.4f}])")
    print(f"\nWrote {os.path.relpath(OUT_PATH, ROOT)}")


if __name__ == "__main__":
    main()
