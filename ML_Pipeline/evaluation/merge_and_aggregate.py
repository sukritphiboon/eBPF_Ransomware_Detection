"""Post-training automation: merge LOFO JSONs from Kaggle/Colab outputs and
produce all Chapter-4 artefacts in one pass.

Workflow after 14 folds finish:
    1. Download outputs manually:
         - Colab heavy (5)     -> Google Drive  /MyDrive/lofo_v478_logs/
         - Kaggle_1 output     -> <notebook>/lofo_v478/  (version Output tab)
         - Kaggle_2 output     -> <notebook>/lofo_v478/
         - Kaggle_3 output     -> <notebook>/lofo_v478/  + clear_ulstm_v478_final.pth
    2. Drop every <Family>.json and the final model into one staging dir.
    3. Run this script; it validates completeness and chains the three
       evaluation scripts (aggregate, plots, clear_compare).

Example:
    python ML_Pipeline/evaluation/merge_and_aggregate.py \\
        --staging ~/Downloads/lofo_v478_outputs \\
        --out ML_Pipeline/logs/lofo_v478 \\
        --models-dir models
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXPECTED_FAMILIES = {
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty",
    "IceFire", "Lockbit", "Monti", "Nitrogen", "RAWorld",
    "RansomEXX", "Royal", "Sodinokibi", "SougoLock",
}

REQUIRED_JSON_KEYS = {"family", "metrics", "labels", "probs"}
FINAL_MODEL_NAME = "clear_ulstm_v478_final.pth"


def _discover_family_jsons(staging: Path) -> dict[str, Path]:
    """Walk staging dir, return {family: json_path} using the 'family' field."""
    found: dict[str, Path] = {}
    collisions: list[tuple[str, Path, Path]] = []
    for p in staging.rglob("*.json"):
        try:
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            print(f"  [WARN] unreadable json, skipping: {p}  ({e})")
            continue
        if not REQUIRED_JSON_KEYS.issubset(data.keys()):
            continue
        fam = data.get("family")
        if fam not in EXPECTED_FAMILIES:
            continue
        if fam in found:
            collisions.append((fam, found[fam], p))
        else:
            found[fam] = p
    for fam, a, b in collisions:
        print(f"  [WARN] duplicate json for {fam}: {a}  AND  {b}")
        print(f"         keeping: {found[fam]}")
    return found


def _validate(found: dict[str, Path]) -> bool:
    missing = sorted(EXPECTED_FAMILIES - found.keys())
    extra = sorted(found.keys() - EXPECTED_FAMILIES)
    print(f"\n[scan] found {len(found)}/14 family JSONs")
    if missing:
        print(f"  missing: {missing}")
    if extra:
        print(f"  extra (ignored): {extra}")
    return not missing


def _copy_jsons(found: dict[str, Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fam, src in sorted(found.items()):
        dst = out_dir / f"{fam}.json"
        if dst.exists() and dst.resolve() == src.resolve():
            continue
        shutil.copy2(src, dst)
        print(f"  [copy] {src.name} -> {dst}")


def _copy_final_model(staging: Path, models_dir: Path) -> Path | None:
    candidates = list(staging.rglob(FINAL_MODEL_NAME))
    if not candidates:
        print(f"\n[model] {FINAL_MODEL_NAME} not found in {staging} "
              f"(ok if final training is still pending)")
        return None
    if len(candidates) > 1:
        print(f"\n[model] multiple candidates, using first:")
        for c in candidates:
            print(f"        {c}")
    src = candidates[0]
    models_dir.mkdir(parents=True, exist_ok=True)
    dst = models_dir / FINAL_MODEL_NAME
    shutil.copy2(src, dst)
    print(f"\n[model] {src} -> {dst}")
    return dst


def _run_step(label: str, cmd: list[str]) -> bool:
    print(f"\n{'=' * 60}\n  {label}\n{'=' * 60}")
    print(f"  $ {' '.join(cmd)}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"  [FAIL] {label} returned {r.returncode}")
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True, type=Path,
                    help="dir holding JSONs downloaded from Kaggle/Drive")
    ap.add_argument("--out", type=Path,
                    default=Path("ML_Pipeline/logs/lofo_v478"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--skip-plots", action="store_true")
    ap.add_argument("--skip-compare", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="continue even if fewer than 14 families present")
    args = ap.parse_args()

    if not args.staging.exists():
        print(f"[error] staging dir not found: {args.staging}")
        return 2

    found = _discover_family_jsons(args.staging)
    complete = _validate(found)
    if not complete and not args.allow_partial:
        print("\n[abort] use --allow-partial to aggregate anyway")
        return 1

    _copy_jsons(found, args.out)
    _copy_final_model(args.staging, args.models_dir)

    py = sys.executable
    root = Path(__file__).resolve().parent
    common = ["--in-dir", str(args.out), "--out-dir", str(args.out)]

    ok = _run_step("aggregate (csv/md/tex)",
                   [py, str(root / "lofo_aggregate.py"), *common])
    if ok and not args.skip_plots:
        _run_step("per-family CM + ROC figures",
                  [py, str(root / "lofo_plots.py"), *common])
    if ok and not args.skip_compare:
        _run_step("CLEAR volume-weighted comparison",
                  [py, str(root / "lofo_clear_compare.py"), *common])

    print(f"\n{'=' * 60}\n  DONE -> {args.out}\n{'=' * 60}")
    for p in sorted(args.out.iterdir()):
        print(f"  {p.name}")
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
