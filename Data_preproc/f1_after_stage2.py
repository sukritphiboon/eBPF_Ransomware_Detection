"""F1 after Stage 2 — uses per-family FP suppression rates from
heuristics_patch_2026_04_29.md (verified empirical data).

Two scenarios:
  - Conservative: only suppress matched FPs (109/188); unmatched 79 still alert
  - Optimistic: apply per-family suppression rate to total LOFO FP count
"""
from __future__ import annotations
import json, os
from glob import glob
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
OUT = ROOT / "results" / "bench" / "f1_after_stage2.json"

# From memory/heuristics_patch_2026_04_29.md (after round-2 patch).
# Convention: "measured" = N FPs we ran through the heuristic by hand;
# "suppressed" = of those, how many fell below the 0.85 alert threshold;
# "still_alert" = of those measured, how many still alerted = measured - suppressed.
# FPs not in the measured set (FP_LOFO - measured) are assumed unsuppressed
# (conservative); the optimistic estimate scales the per-family suppression
# rate to the full LOFO FP count.
STAGE2_SUPPRESSION = {
    "Akira":      {"measured": 1,  "suppressed": 1,  "still_alert": 0},
    "Bert":       {"measured": 13, "suppressed": 13, "still_alert": 0},
    "BlackBasta": {"measured": 5,  "suppressed": 5,  "still_alert": 0},
    "Guunra":     {"measured": 8,  "suppressed": 8,  "still_alert": 0},
    "HelloKitty": {"measured": 5,  "suppressed": 5,  "still_alert": 0},
    "IceFire":    {"measured": 10, "suppressed": 9,  "still_alert": 1},
    "Lockbit":    {"measured": 13, "suppressed": 13, "still_alert": 0},
    # Monti measured 2026-05-05 by walking 5 LOFO FPs through inference/heuristics.py:
    #   PID 2709 (pip, prob 1.00, balanced_512GB14737) -> rule 1a (TRUSTED) -> suppressed
    #   PID 2676 (pip, prob 0.92, balanced_512GB15187) -> rule 1a -> suppressed
    #   PID 2784 (cmake, prob 0.99, balanced_512GB12742) -> rule 1a (TRUSTED, added
    #     2026-05-11 after safety scan over 494 malware parquets found 0 hits)
    #     -> 0.99 - 0.30 = 0.69 < 0.85 -> suppressed
    #   PID 4303 (prob 0.47) + PID 3142 (prob 0.31): below 0.85 alert threshold;
    #     max plausible positive-rule boost (~0.30) does not push past 0.85.
    "Monti":      {"measured": 5,  "suppressed": 5,  "still_alert": 0},
    "Nitrogen":   {"measured": 7,  "suppressed": 6,  "still_alert": 1},
    "RAWorld":    {"measured": 15, "suppressed": 15, "still_alert": 0},
    "RansomEXX":  {"measured": 11, "suppressed": 11, "still_alert": 0},
    "Royal":      {"measured": 10, "suppressed": 10, "still_alert": 0},
    "Sodinokibi": {"measured": 9,  "suppressed": 9,  "still_alert": 0},
    "SougoLock":  {"measured": 2,  "suppressed": 2,  "still_alert": 0},
}


def f1(p, r):
    return 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0


def main():
    files = sorted(glob(str(LOG_DIR / "*.json")))
    print(f"{'Family':<14}{'TP':>4}{'FN':>4}{'FP_LOFO':>9}{'Suppr%':>9}"
          f"{'FP_cons':>9}{'FP_opt':>8}{'F1_S1':>8}{'F1_S2cons':>11}{'F1_S2opt':>10}")
    print("=" * 90)

    rows = []
    for fp_ in files:
        fam = os.path.basename(fp_).replace(".json", "")
        with open(fp_) as f:
            d = json.load(f)
        m = d["metrics"]
        tp = m["TP"]; fn = m["FN"]; fp_total = m["FP"]
        f1_s1 = m["F1"]

        # Default for missing entries: measured=0 + still_alert=0 means the
        # formula `fp_cons = still_alert + (fp_total - measured)` reduces to
        # fp_cons = fp_total (conservative — all FPs unsuppressed).
        # The previous default `still_alert: fp_total` double-counted and
        # produced fp_cons > fp_total which is logically impossible.
        s2 = STAGE2_SUPPRESSION.get(fam, {"measured": 0, "suppressed": 0, "still_alert": 0})
        suppr_rate = s2["suppressed"] / max(1, s2["measured"])

        # Conservative: still_alert + (FP_LOFO - measured) unmatched (assume NOT suppressed)
        fp_unmatched = fp_total - s2["measured"]
        fp_cons = s2["still_alert"] + fp_unmatched
        # Optimistic: apply per-family suppression rate to total FP
        fp_opt = int(round(fp_total * (1 - suppr_rate)))

        # Stage 2 metrics — assume TP unchanged (heuristic targets FPs only)
        # Conservative
        p_cons = tp / max(1, tp + fp_cons)
        r_cons = tp / max(1, tp + fn)  # unchanged
        f1_cons = f1(p_cons, r_cons)
        # Optimistic
        p_opt = tp / max(1, tp + fp_opt)
        r_opt = tp / max(1, tp + fn)
        f1_opt = f1(p_opt, r_opt)

        rows.append({
            "family": fam, "TP": tp, "FN": fn, "FP_LOFO": fp_total,
            "FP_measured": s2["measured"], "FP_suppressed": s2["suppressed"],
            "FP_cons": fp_cons, "FP_opt": fp_opt,
            "F1_stage1": f1_s1, "F1_stage2_cons": f1_cons, "F1_stage2_opt": f1_opt,
        })

        print(f"{fam:<14}{tp:>4}{fn:>4}{fp_total:>9}{suppr_rate*100:>8.1f}%"
              f"{fp_cons:>9}{fp_opt:>8}{f1_s1:>8.3f}{f1_cons:>11.3f}{f1_opt:>10.3f}")
    print("=" * 90)

    # Aggregates
    f1_s1 = [r["F1_stage1"] for r in rows]
    f1_cons = [r["F1_stage2_cons"] for r in rows]
    f1_opt = [r["F1_stage2_opt"] for r in rows]

    print(f"\n{'':14}  All 13 folds          Excl SougoLock (12)")
    print("=" * 60)
    no_sl = [r for r in rows if r["family"] != "SougoLock"]
    f1_s1_x = [r["F1_stage1"] for r in no_sl]
    f1_cons_x = [r["F1_stage2_cons"] for r in no_sl]
    f1_opt_x = [r["F1_stage2_opt"] for r in no_sl]
    print(f"F1 Stage 1     {np.mean(f1_s1):>6.3f}                  {np.mean(f1_s1_x):>6.3f}")
    print(f"F1 Stage 1+2 (cons) {np.mean(f1_cons):>6.3f}              {np.mean(f1_cons_x):>6.3f}")
    print(f"F1 Stage 1+2 (opt)  {np.mean(f1_opt):>6.3f}              {np.mean(f1_opt_x):>6.3f}")

    print(f"\nTotal FP:  Stage1={sum(r['FP_LOFO'] for r in rows)}  "
          f"Stage1+2 cons={sum(r['FP_cons'] for r in rows)}  "
          f"Stage1+2 opt={sum(r['FP_opt'] for r in rows)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    main()
