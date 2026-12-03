"""GPU-free pre-screen: predict which families survive the no-aux ablation.

Generalises probe_guunra_noaux_fingerprint.py from one family to all 14. Under
the no-aux ablation the 3 auxiliary bits (RENAME/WaR/RaR) are zeroed and
opcode_q = min(model_opcode, 1) clips RENAME(5) -> 1 (== WRITE). This script
measures, per family, how separable malware is from benign in the *no-aux token
space* (opcode_q / size_q / offset-bucket only) WITHOUT retraining the uLSTM.

It answers a reviewer-grade question -- "would the other families survive
dropping the aux bits?" -- before spending GPU on 6 more retrains.

Validation anchors (families already retrained no-aux, results/no_aux/*.json):
  survivors (MDR stays 0%): Bert, Guunra, IceFire, Lockbit, Monti, RAWorld, RansomEXX
  collapse  (MDR 0 -> 89.7%): BlackBasta  (encrypt-in-place; signal is the WaR bit)
If the probe is a good predictor, the 7 survivors score HIGH no-aux separability
and BlackBasta scores LOW. We then read off predictions for the 6 un-run families.

This is a LINEAR token-space test: it proves the *information* is present in the
no-aux fields, not that the uLSTM uses it. delta_t excluded (conservative).
Caveat: SougoLock already fails at BASELINE (MDR 100%, tokeniser offset
resolution) -- a low score there is a baseline limitation, not an aux effect.

RESULT (2026-06-02): the predictor FAILS. It misses BlackBasta (the only known
collapse), is dominated by a log_volume confound, and cannot distinguish RAWorld
(in-place, survives) from BlackBasta (in-place, collapses). Kept as a documented
negative result: aux-bit dependence is a *sequential* (WaR-overlap) property
invisible to static per-process histograms. See results/no_aux/separability_prescreen.md.

Usage: uv run python Data_preproc/probe_noaux_separability_all_families.py
Output: results/no_aux/separability_prescreen.{json,md}
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "inference")
from tokenizer import remap_opcode  # noqa

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
MIN_EVENTS = 5
N_BENIGN_PARQUETS = 45
N_BENIGN_BALANCED = 1500
COLS = ["OpCode", "Offset (Bytes)", "Size (Bytes)", "Label", "Process ID"]
rng = np.random.default_rng(SEED)

FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]

# Known no-aux LOFO outcomes (results/no_aux/*.json) used as validation anchors.
KNOWN_NOAUX = {
    "Bert": "survive", "Guunra": "survive", "IceFire": "survive",
    "Lockbit": "survive", "Monti": "survive", "RAWorld": "survive",
    "RansomEXX": "survive", "BlackBasta": "collapse",
}
SCALAR_NAMES = ["mean_size_q", "frac_offset0", "frac_opcode1", "log_volume"]


def fields(op_raw, size, offset):
    """Vectorised no-aux token fields (aux bits already irrelevant)."""
    remap = {int(o): remap_opcode(int(o)) for o in np.unique(op_raw)}
    mop = np.array([remap[int(o)] for o in op_raw])
    opcode_q = np.minimum(mop, 1)                                    # READ=0 else 1
    size_q = np.minimum(np.floor(np.log2(size.astype(float) + 1.0)), 15).astype(int)
    pages = (offset.astype(np.int64) // 4096)
    off_bucket = (((pages >> 2) & 0xF) << 2 | (pages & 0x3)).astype(int)  # 0..63
    return opcode_q, size_q, off_bucket


def proc_feature(opcode_q, size_q, off_bucket):
    """96-dim normalised histogram: (opcode_q x size_q)=32 + off_bucket=64."""
    h1 = np.bincount(opcode_q * 16 + size_q, minlength=32)[:32]
    h2 = np.bincount(off_bucket, minlength=64)[:64]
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
    """Per-process no-aux fields for Label==want_label processes with >=MIN_EVENTS."""
    out = []
    for f in parquets:
        try:
            df = pd.read_parquet(f, columns=COLS)
        except Exception:
            continue
        for pid, idx in df.groupby("Process ID").indices.items():
            sub = df.iloc[idx]
            if int(sub["Label"].max()) != want_label or len(sub) < MIN_EVENTS:
                continue
            out.append(fields(sub["OpCode"].values,
                              sub["Size (Bytes)"].values,
                              sub["Offset (Bytes)"].values))
    return out


def family_globs(fam):
    # malware recordings live under the family dir; benign under Benign_Only.
    pats = [
        f"dataset_final_for_ai/{fam}/**/recording_filtered.parquet",
        f"dataset_final_for_ai/{fam}/**/*.parquet",
    ]
    for p in pats:
        files = sorted(glob.glob(str(ROOT / p), recursive=True))
        if files:
            return files
    return []


def main():
    bfiles = sorted(glob.glob(str(ROOT / "dataset_final_for_ai/Benign_Only/**/*.parquet"),
                              recursive=True))[:N_BENIGN_PARQUETS]
    print(f"benign parquets={len(bfiles)} (collected once, reused for every family)")
    benign_all = collect(bfiles, want_label=0)
    sel = rng.choice(len(benign_all), size=min(N_BENIGN_BALANCED, len(benign_all)), replace=False)
    benign_bal = [benign_all[i] for i in sel]
    benign_scalars = [scalar_feats(*p) for p in benign_all]
    print(f"benign procs={len(benign_all)} (balanced sample for LogReg = {len(benign_bal)})\n")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for fam in FAMILIES:
        mfiles = family_globs(fam)
        mw = collect(mfiles, want_label=1)
        if len(mw) < 2:
            print(f"{fam:12s} SKIP (malware procs={len(mw)}, files={len(mfiles)})")
            continue

        # (A) single-field separability AUC (full benign pool; AUC imbalance-robust)
        yA = np.array([1] * len(mw) + [0] * len(benign_all))
        mw_scalars = [scalar_feats(*p) for p in mw]
        sc = mw_scalars + benign_scalars
        single = {}
        for name in SCALAR_NAMES:
            x = np.array([s[name] for s in sc])
            auc = roc_auc_score(yA, x)
            single[name] = round(max(auc, 1 - auc), 4)   # direction-agnostic
        best_field = max(single, key=single.get)

        # (B) combined no-aux histogram LogReg AUC (balanced benign, 5-fold CV)
        procs = mw + benign_bal
        y = np.array([1] * len(mw) + [0] * len(benign_bal))
        X = np.array([proc_feature(*p) for p in procs])
        combined = float(cross_val_score(
            LogisticRegression(max_iter=2000, C=1.0), X, y, cv=cv, scoring="roc_auc").mean())

        # prediction: high separability -> survives no-aux. 0.95 echoes the
        # AUC>=0.999 band the 7 retrained survivors hold; >=0.85 = likely-survive.
        if combined >= 0.95:
            pred = "survive"
        elif combined >= 0.85:
            pred = "likely-survive"
        else:
            pred = "at-risk"
        anchor = KNOWN_NOAUX.get(fam, "")
        agree = "" if not anchor else ("OK" if anchor.startswith(pred[:4]) or
                 (anchor == "survive" and pred != "at-risk") else "MISS")

        rows.append({
            "family": fam, "n_malware": len(mw), "single_field_auc": single,
            "best_field": best_field, "combined_noaux_auc": round(combined, 4),
            "prediction": pred, "known_noaux": anchor, "anchor_agreement": agree,
        })
        tag = f"  [anchor={anchor} {agree}]" if anchor else ""
        print(f"{fam:12s} n={len(mw):3d}  combined no-aux AUC={combined:.4f}  "
              f"best={best_field}({single[best_field]:.3f})  -> {pred}{tag}")

    out = {
        "seed": SEED, "min_events": MIN_EVENTS, "n_benign_parquets": len(bfiles),
        "n_benign_procs": len(benign_all), "note":
        "Linear no-aux token-space separability pre-screen. Proves information is "
        "present in no-aux fields; not a uLSTM feature attribution. SougoLock fails "
        "at baseline (tokeniser offset resolution) independent of aux.",
        "families": rows,
    }
    MIRROR = ROOT / "results" / "no_aux"
    MIRROR.mkdir(parents=True, exist_ok=True)
    (MIRROR / "separability_prescreen.json").write_text(json.dumps(out, indent=2))

    # markdown summary — honest negative result
    misses = [r["family"] for r in rows if r["anchor_agreement"] == "MISS"]
    n_known = sum(1 for r in rows if r["known_noaux"])
    n_ok = sum(1 for r in rows if r["anchor_agreement"] == "OK")
    vol_best = sum(1 for r in rows if r["best_field"] == "log_volume")
    md = ["**No-aux survival pre-screen — FAILED VALIDATION (negative result).** "
          "Attempt to predict, without GPU retraining, which families survive the no-aux "
          "ablation by measuring linear separability of malware vs benign in the no-aux "
          "token space (opcode_q + size_q + offset-bucket; aux bits zeroed). The intent "
          "was: high static separability => signal independent of aux => should survive. "
          "**This predictor does not work** — see verdict below.",
          "",
          "| Family | n_mw | combined no-aux AUC | best single field | prediction | known no-aux | agree |",
          "|---|---:|---:|---|---|---|---|"]
    for r in rows:
        bf = f"{r['best_field']} ({r['single_field_auc'][r['best_field']]:.3f})"
        md.append(f"| {r['family']} | {r['n_malware']} | {r['combined_noaux_auc']:.4f} | "
                  f"{bf} | {r['prediction']} | {r['known_noaux'] or '—'} | {r['anchor_agreement'] or '—'} |")
    md += ["",
           "**Verdict — do NOT use this to claim the un-run families survive.**",
           "",
           f"- The probe agrees with {n_ok}/{n_known} anchors, but the one it MISSES is "
           f"**{', '.join(misses) or 'none'}** — the *only* family known to collapse under "
           "no-aux. It scores BlackBasta AUC = 1.0 (\"survive\") when reality is MDR "
           "0 % → 89.7 %. Getting the single decisive case wrong invalidates the predictor.",
           "- **Why it fails (1) — sequential vs static.** BlackBasta's signal is the WaR "
           "(write-after-read overlap) bit: a *temporal* relationship between consecutive "
           "events on the same byte range. A per-process histogram of opcode/size/offset "
           "cannot encode \"this write overlaps a prior read\" — that is exactly what the "
           "aux bit does. The probe still separates BlackBasta by sheer volume, which is "
           "not the signal the no-aux uLSTM loses.",
           f"- **Why it fails (2) — volume confound.** `log_volume` is the best single "
           f"field for {vol_best}/{len(rows)} families, so the probe largely asks \"is this "
           "a high-event-count process?\" — separating malware from typical benign but "
           "saying nothing about aux-bit dependence.",
           "- **Why it fails (3) — no power in the ambiguous class.** RAWorld and BlackBasta "
           "share the same pattern (small-chunk in-place) and both score AUC ≈ 1.0, yet "
           "RAWorld **survives** no-aux and BlackBasta **collapses**. The probe cannot tell "
           "them apart — precisely the cases where a predictor would be needed.",
           "",
           "**Useful corollary (thesis-grade).** BlackBasta remaining perfectly separable in "
           "static token space (AUC 1.0) while collapsing under no-aux is independent evidence "
           "that its detection genuinely rides on the *sequential* WaR-overlap signal, not on "
           "any static distributional difference — reinforcing the Table 4.18 mechanism.",
           "",
           "Caveat: SougoLock fails at baseline (MDR 100 %, tokeniser offset resolution) "
           "independent of the aux bits — a low score there would not be an aux effect. "
           "Reproducible via `python Data_preproc/probe_noaux_separability_all_families.py`."]
    (MIRROR / "separability_prescreen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[save] results/no_aux/separability_prescreen.{{json,md}}")
    if misses:
        print(f"[warn] anchor MISSES: {misses} — probe disagrees with retrained truth there")


if __name__ == "__main__":
    main()
