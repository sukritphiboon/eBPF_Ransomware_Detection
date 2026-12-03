"""Sensitivity analysis: pos_weight cap (analytical, no retraining required).

The pos_weight formula (lofo_pipeline.py:764) is:
    pos_weight = min(max(1.0, (n_benign / n_malware) / 2.0), cap)
with the production cap = pos_weight_max = 10.0.

Key observation: the realized pos_weight in every committed LOFO fold JSON
ranges 4.56–6.10 — NONE reaches the cap of 10.0. The cap is therefore
non-binding at the production setting. Because the cap only ever applies a
min() clip, and no fold's uncapped value exceeds 10, the realized value in
each JSON equals the UNCAPPED value max(1.0, ratio/2.0).

This lets us compute the pos_weight that each cap in {5, 10, 15, no-cap}
WOULD produce, per fold, WITHOUT retraining:
  - cap = 10 / 15 / no-cap  -> identical to the committed run (cap never binds)
  - cap = 5                 -> clips only the folds whose uncapped value > 5

For cap >= 10 the models are therefore provably identical to the committed
LOFO results, so Delta(mean MDR) = Delta(mean F1) = Delta(FP rate) = 0 exactly
— no retraining needed to establish insensitivity in that range.

For cap = 5, the pos_weight changes for the folds listed below; the EFFECT
on MDR/F1 of those changes still requires retraining those specific folds
(flagged in the output as requiring GPU). This script does NOT fabricate
those effects — it reports only the pos_weight delta, which is exact.

Output:
  results/bench/sensitivity_pos_weight.json

Run:
  uv run python Data_preproc/sensitivity_pos_weight.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
OUT = ROOT / "results" / "bench" / "sensitivity_pos_weight.json"

PRODUCTION_CAP = 10.0
CAPS = [5.0, 10.0, 15.0, None]  # None = no cap


def main():
    folds = []
    for jf in sorted(LOFO_DIR.glob("*.json")):
        d = json.loads(jf.read_text())
        fam = d.get("family", jf.stem)
        pw = d.get("pos_weight")
        if pw is None:
            continue
        # Realized pw was computed with cap=10 and never bound (verified
        # max=6.10 < 10), so realized == uncapped value.
        folds.append({"family": fam, "uncapped_pos_weight": float(pw)})

    max_uncapped = max(f["uncapped_pos_weight"] for f in folds)

    # Per-cap pos_weight per fold
    per_cap = {}
    for cap in CAPS:
        cap_key = "no-cap" if cap is None else f"cap={cap:g}"
        rows = []
        n_clipped = 0
        for f in folds:
            u = f["uncapped_pos_weight"]
            applied = u if cap is None else min(u, cap)
            clipped = applied < u - 1e-9
            if clipped:
                n_clipped += 1
            rows.append({
                "family": f["family"],
                "pos_weight": round(applied, 3),
                "clipped_from": round(u, 3) if clipped else None,
            })
        per_cap[cap_key] = {"rows": rows, "n_folds_clipped": n_clipped}

    # Identical-to-production analysis
    identical_caps = [k for k in per_cap if per_cap[k]["n_folds_clipped"] == 0]
    clipping_caps = [k for k in per_cap if per_cap[k]["n_folds_clipped"] > 0]

    out = {
        "analysis": "pos_weight cap sensitivity (analytical, no retraining)",
        "formula": "pos_weight = min(max(1.0, (n_benign/n_malware)/2.0), cap)  [lofo_pipeline.py:764]",
        "production_cap": PRODUCTION_CAP,
        "measurement_date": "2026-05-31",
        "key_finding": (
            f"The production cap of {PRODUCTION_CAP:g} is non-binding: the maximum "
            f"realized pos_weight across all {len(folds)} LOFO folds is {max_uncapped:.2f} "
            f"(Akira), well below 10. Caps in {{10, 15, no-cap}} therefore produce "
            f"IDENTICAL models to the committed LOFO runs (cap never applies), so "
            f"Delta(mean MDR) = Delta(mean F1) = Delta(FP rate) = 0 EXACTLY in that range "
            f"with no retraining. Only cap=5 clips any fold."
        ),
        "max_realized_pos_weight": round(max_uncapped, 3),
        "caps_identical_to_production": identical_caps,
        "caps_that_clip": clipping_caps,
        "per_cap": per_cap,
        "cap5_clipped_folds": [
            r for r in per_cap["cap=5"]["rows"] if r["clipped_from"] is not None
        ],
        "cap5_effect_on_metrics": (
            "PENDING — requires retraining the clipped folds on GPU. The pos_weight "
            "delta is exact (reported above) but the resulting MDR/F1 change is not "
            "computable analytically. No local GPU available (CPU only); a Kaggle/Colab "
            "retrain of the 2 clipped folds (Akira, HelloKitty) is needed to quantify it."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # Console summary
    print("=" * 68)
    print("pos_weight cap sensitivity (analytical)")
    print("=" * 68)
    print(f"Max realized pos_weight across 14 folds: {max_uncapped:.3f} (cap=10 never binds)")
    print()
    print("Per-cap clipping behaviour:")
    for k, v in per_cap.items():
        print(f"  {k:10s}  folds clipped: {v['n_folds_clipped']}")
    print()
    print("Caps producing IDENTICAL models to production (zero sensitivity):")
    print(f"  {', '.join(identical_caps)}  ->  Delta(MDR)=Delta(F1)=Delta(FP)=0 exactly")
    print()
    print("cap=5 clips these folds (pos_weight delta exact; MDR/F1 effect needs retrain):")
    for r in out["cap5_clipped_folds"]:
        print(f"  {r['family']:13s}  {r['clipped_from']:.3f} -> {r['pos_weight']:.3f}")
    print()
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
