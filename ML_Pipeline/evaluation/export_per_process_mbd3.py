"""Eval-only re-export of per-process MBD3 for LOFO folds (sidecar JSON).

Why
---
Thesis Fig 4.8 (per-process bytes-to-detection) needs a pooled *all-family*
per-process distribution.  Only ``Bert.json`` and ``Sodinokibi.json`` in
``ML_Pipeline/logs/lofo_merged/`` carry ``per_process_mbd3_kb`` — the other
12 folds were logged before the field existed.  This script replays each
fold's held-out malware processes through that fold's frozen ``_best.pth``
checkpoint and exports ``per_process_mbd3_kb`` + metadata, WITHOUT retraining
and WITHOUT touching the authoritative fold JSONs (writes sidecars).

Faithfulness
------------
It does NOT reimplement anything — it imports and calls the exact functions
``run_lofo_fold`` uses (``ProcessLevelDataset``, ``_compute_mdr_mbd3``,
``Clear_uLSTM``, ``Config``).  ``build_lofo_split`` puts the *entire* held-out
family in the test split (``test = b_test + unseen_files``), and
``_compute_mdr_mbd3`` skips ``label == 0`` rows, so per-process malware values
are independent of the benign sample → we build the test dataset from the
family's parquets only (benign_cap=0).  P75 is order-independent, so the
exported multiset reproduces ``metrics.MBD3_KB`` regardless of file ordering.

This deliberately AVOIDS ``kaggle_eval_all_families.py`` — that script loads a
single ``best_clear_ulstm.pth`` (the final model) for every family, i.e. the
"checkpoint selection" bug flagged in memory ``project_eval_script_bugs``.
Here each fold uses ITS OWN ``<Family>_best.pth``.

Validation gate (per request thesis/notes/per_process_mbd3_rerun_request.md)
---------------------------------------------------------------------------
For every fold: P75 of the exported detected ``per_process_mbd3_kb`` must
equal the fold JSON's ``metrics.MBD3_KB`` exactly, and (tp, fn) must equal the
fold JSON's ``metrics.TP/FN``.  A mismatch aborts that fold (no sidecar
written) unless --force.

Run (local CPU is fine — 182K-param model):
    uv run python ML_Pipeline/evaluation/export_per_process_mbd3.py --family Sodinokibi
    uv run python ML_Pipeline/evaluation/export_per_process_mbd3.py --all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))

from lofo_pipeline import (  # noqa: E402
    Config,
    Clear_uLSTM,
    ProcessLevelDataset,
    discover_files,
    _family_in_path,
    _compute_mdr_mbd3,
)

DATA_ROOT = ROOT / "dataset_final_for_ai"
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
CKPT_DIR = LOFO_DIR / "ckpt"
OUT_DIR = LOFO_DIR  # sidecars land next to the fold JSONs

# Already carry per_process_mbd3_kb (backfilled); used as faithfulness oracles.
REFERENCE_FOLDS = {"Bert", "Sodinokibi"}

ALL_FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]


def p75_detected(per_process_kb):
    det = [x for x in per_process_kb if x is not None]
    if not det:
        return None
    return round(float(np.percentile(det, 75)), 1)


def export_family(family: str, force: bool = False) -> dict:
    fold_json_path = LOFO_DIR / f"{family}.json"
    fold = json.loads(fold_json_path.read_text())
    ref_metrics = fold.get("metrics", {})
    ref_mbd3_kb = ref_metrics.get("MBD3_KB")
    ref_tp, ref_fn = ref_metrics.get("TP"), ref_metrics.get("FN")

    ckpt_path = CKPT_DIR / f"{family}_best.pth"
    if not ckpt_path.exists():
        return {"family": family, "status": "SKIP_NO_CKPT", "ckpt": str(ckpt_path)}

    cfg = Config()  # pinned hyperparams; threshold=0.30, chunk=100, stateful=True
    device = torch.device("cpu")  # tiny model; matches backfill_meta device

    all_files = discover_files(DATA_ROOT, cfg)
    unseen_files = [f for f in all_files if _family_in_path(f, family)]
    if not unseen_files:
        return {"family": family, "status": "SKIP_NO_FILES"}

    test_ds = ProcessLevelDataset(
        unseen_files, cfg, benign_cap=0, downsample_events=False,
        seed=cfg.seed + 2, store_sizes=True, desc_prefix=f"{family} test ",
        cache_dir=None,
    )

    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck.get("model_state", ck)
    model.load_state_dict(state)
    model.to(device)

    mdr, mbd3, tp, fn, per_process_mbd3_kb, per_process_meta = _compute_mdr_mbd3(
        model, test_ds, device, cfg
    )
    per_process_meta = [list(m) for m in per_process_meta]
    new_p75 = p75_detected(per_process_mbd3_kb)

    # ── Validation gate ──
    p75_ok = (ref_mbd3_kb is None and new_p75 is None) or (
        new_p75 is not None and ref_mbd3_kb is not None
        and abs(new_p75 - ref_mbd3_kb) < 0.05
    )
    tpfn_ok = (tp == ref_tp) and (fn == ref_fn)

    result = {
        "family": family,
        "n_malware_procs": len(per_process_mbd3_kb),
        "tp": tp, "fn": fn, "ref_tp": ref_tp, "ref_fn": ref_fn,
        "new_p75_kb": new_p75, "ref_mbd3_kb": ref_mbd3_kb,
        "p75_match": p75_ok, "tpfn_match": tpfn_ok,
        "status": "OK" if (p75_ok and tpfn_ok) else "GATE_FAIL",
    }

    # Oracle check for the two backfilled reference folds (multiset equality).
    if family in REFERENCE_FOLDS:
        ref_arr = sorted(x for x in fold.get("per_process_mbd3_kb", []) if x is not None)
        new_arr = sorted(x for x in per_process_mbd3_kb if x is not None)
        same_len = len(ref_arr) == len(new_arr)
        max_dev = (max((abs(a - b) for a, b in zip(ref_arr, new_arr)), default=0.0)
                   if same_len else None)
        result["oracle_same_count"] = same_len
        result["oracle_max_dev_kb"] = max_dev
        result["oracle_match"] = same_len and (max_dev is not None and max_dev < 0.5)

    if (p75_ok and tpfn_ok) or force:
        sidecar = OUT_DIR / f"per_process_mbd3_{family}.json"
        sidecar.write_text(json.dumps({
            "family": family,
            "source": "export_per_process_mbd3.py (eval-only, <Family>_best.pth, threshold=0.30)",
            "decision_threshold": cfg.decision_threshold,
            "per_process_mbd3_kb": per_process_mbd3_kb,
            "per_process_mbd3_metadata": per_process_meta,
            "tp": tp, "fn": fn, "mdr": round(mdr, 2),
            "p75_kb": new_p75,
            "validation": {"ref_mbd3_kb": ref_mbd3_kb, "p75_match": p75_ok,
                           "tpfn_match": tpfn_ok},
        }, indent=2))
        result["sidecar"] = str(sidecar.relative_to(ROOT))

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", help="single family")
    ap.add_argument("--all", action="store_true", help="all 14 folds")
    ap.add_argument("--force", action="store_true",
                    help="write sidecar even if gate fails")
    args = ap.parse_args()

    fams = ALL_FAMILIES if args.all else [args.family]
    if not fams or fams == [None]:
        ap.error("pass --family <Name> or --all")

    rows = []
    for fam in fams:
        r = export_family(fam, force=args.force)
        rows.append(r)
        print(f"\n=== {fam} ===")
        print(json.dumps(r, indent=2, ensure_ascii=False))

    print("\n\n===== SUMMARY =====")
    for r in rows:
        st = r["status"]
        extra = ""
        if "oracle_match" in r:
            extra = f"  oracle={r['oracle_match']} (maxdev={r.get('oracle_max_dev_kb')})"
        print(f"  {r['family']:12s} {st:12s} "
              f"p75={r.get('new_p75_kb')} ref={r.get('ref_mbd3_kb')} "
              f"tp/fn={r.get('tp')}/{r.get('fn')} ref={r.get('ref_tp')}/{r.get('ref_fn')}{extra}")


if __name__ == "__main__":
    main()
