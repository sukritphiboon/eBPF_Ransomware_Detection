"""Import Akira cap=100 results from Google Drive (or any local copy of
the Drive tree) into ML_Pipeline/logs/ so the JSONs are checked in and
reproducible locally.

Use after running `LOFO_colab_akira_cap_test.ipynb` (eval-only) and/or
`LOFO_colab_akira_cap_retrain.ipynb` (full retrain) on Colab.

Steps:
  1. Download the Drive folder(s) to a local path (via Drive UI, rclone,
     or `google-drive-ocamlfuse`).  For example:
         C:/Users/sukri/Downloads/lofo_akira_cap100/
         C:/Users/sukri/Downloads/lofo_akira_cap100_retrain/
  2. Run this script with --src pointing at the download root.  It will:
     - Copy Akira.json + Akira_baseline.json into
       ML_Pipeline/logs/lofo_merged_cap100/  (eval-only)  OR
       ML_Pipeline/logs/lofo_merged_cap100_retrain/  (retrain)
     - Optionally include ckpt/Akira_latest.pth (with --with-ckpt).
       Checkpoints are large (~5 MB) and safe to commit for this
       project; omit --with-ckpt if you'd rather store them out-of-band.

Usage:
    python ML_Pipeline/evaluation/import_akira_cap_results.py \
        --src C:/Users/sukri/Downloads/lofo_akira_cap100 \
        --mode eval-only
    python ML_Pipeline/evaluation/import_akira_cap_results.py \
        --src C:/Users/sukri/Downloads/lofo_akira_cap100_retrain \
        --mode retrain \
        --with-ckpt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _print_metrics(path: Path, tag: str) -> None:
    if not path.is_file():
        print(f"  [SKIP] {tag}: not found at {path}")
        return
    try:
        m = json.loads(path.read_text())["metrics"]
    except Exception as e:
        print(f"  [WARN] {tag}: cannot parse metrics -- {e}")
        return
    print(
        f"  {tag}: MDR={m.get('MDR','?')}%  AUC={m.get('AUC','?')}  "
        f"TP={m.get('TP','?')}  FN={m.get('FN','?')}  FP={m.get('FP','?')}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True,
                    help="Local copy of the Drive folder containing Akira.json / "
                         "Akira_baseline.json / (optionally) ckpt/*.pth")
    ap.add_argument("--mode", choices=["eval-only", "retrain"], required=True,
                    help="Controls the destination folder name under "
                         "ML_Pipeline/logs/.")
    ap.add_argument("--with-ckpt", action="store_true",
                    help="Also copy ckpt/Akira_latest.pth and Akira_best.pth "
                         "(each ~5 MB).")
    args = ap.parse_args()

    assert args.src.is_dir(), f"not a directory: {args.src}"

    dst_name = (
        "lofo_merged_cap100"
        if args.mode == "eval-only"
        else "lofo_merged_cap100_retrain"
    )
    dst_dir = REPO_ROOT / "ML_Pipeline" / "logs" / dst_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Required files.
    required = ["Akira.json", "Akira_baseline.json"]
    copied = 0
    missing: list[str] = []
    for name in required:
        src = args.src / name
        if src.is_file():
            dst = dst_dir / name
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing.append(name)

    if args.with_ckpt:
        ckpt_src = args.src / "ckpt"
        ckpt_dst = dst_dir / "ckpt"
        ckpt_dst.mkdir(exist_ok=True)
        for name in ("Akira_latest.pth", "Akira_best.pth"):
            src = ckpt_src / name
            if src.is_file():
                shutil.copy2(src, ckpt_dst / name)
                copied += 1
            else:
                missing.append(f"ckpt/{name}")

    print(f"Imported {copied} files -> {dst_dir.relative_to(REPO_ROOT)}")
    if missing:
        print(f"Missing in src: {missing}")

    # Summary of the imported metrics for at-a-glance verification.
    print()
    print("Imported metrics:")
    _print_metrics(dst_dir / "Akira_baseline.json", "baseline (no cap)")
    _print_metrics(dst_dir / "Akira.json", f"cap=100 ({args.mode})")

    print()
    print("Next steps:")
    print(f"  git add ML_Pipeline/logs/{dst_name}/")
    print(f"  git commit -m 'feat(lofo): Akira cap=100 {args.mode} result'")


if __name__ == "__main__":
    main()
