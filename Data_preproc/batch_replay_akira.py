"""Batch-replay all Akira LOFO runs (137 runs across 11 hash variants) for Figure 4.8.

For each Akira run directory under dataset_final_for_ai/Akira/RUN_*:
  1. Identify the malware PID from recording_filtered.parquet (Label=1)
  2. Extract the binary hash from process_tree.parquet (cmdline regex)
  3. Run inference/replay_per_chunk.py for that (run, pid)
  4. Save per-chunk timeline JSON to results/replay/Akira/<run_id>.json

After the batch, plot_figure_4_8.py groups runs by hash variant
(0ee1d284ed663073 = FN group; others = TP group) and renders Figure 4.8
with median + 95% bootstrap CI bands.

Idempotent: skips runs that already have an output JSON.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT / "dataset_final_for_ai" / "Akira"
CKPT = PROJECT / "ML_Pipeline" / "logs" / "lofo_merged" / "ckpt" / "Akira_best.pth"
OUT_DIR = PROJECT / "results" / "replay" / "Akira"
REPLAY_SCRIPT = PROJECT / "inference" / "replay_per_chunk.py"

HASH_RE = re.compile(r"([0-9a-f]{40,64})")


def find_malware_pid(parquet_path: Path) -> int | None:
    """Return the (first) malware PID in a recording_filtered.parquet."""
    df = pd.read_parquet(parquet_path, columns=["Process ID", "Label"])
    mw = df[df["Label"] == 1]["Process ID"].unique()
    return int(mw[0]) if len(mw) else None


def find_hash(run_dir: Path) -> str | None:
    pt = run_dir / "process_tree.parquet"
    if not pt.exists():
        return None
    df = pd.read_parquet(pt, columns=["Command Line"])
    for line in df["Command Line"].dropna().astype(str):
        m = HASH_RE.search(line)
        if m:
            return m.group(1)[:16]
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = sorted(p for p in DATASET_ROOT.glob("RUN_*") if p.is_dir())
    print(f"[batch] {len(runs)} Akira runs found")
    print(f"[batch] ckpt: {CKPT}")
    print(f"[batch] out:  {OUT_DIR}")

    inventory = OUT_DIR / "_inventory.json"
    inv = {}

    t_start = time.time()
    n_done = 0
    n_skipped = 0
    n_failed = 0
    for run_dir in runs:
        run_id = run_dir.name
        out_path = OUT_DIR / f"{run_id}.json"

        parquet = run_dir / "recording_filtered.parquet"
        if not parquet.exists():
            print(f"[skip] {run_id}: no recording_filtered.parquet")
            n_failed += 1
            continue

        hash16 = find_hash(run_dir)
        pid = find_malware_pid(parquet)
        if pid is None:
            print(f"[skip] {run_id}: no malware PID")
            n_failed += 1
            continue

        inv[run_id] = {"hash": hash16, "pid": pid, "out": out_path.name}

        if out_path.exists():
            n_skipped += 1
            continue

        cmd = [
            sys.executable,
            str(REPLAY_SCRIPT),
            "--ckpt", str(CKPT),
            "--parquet", str(parquet),
            "--pid", str(pid),
            "--out", str(out_path),
        ]
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                print(f"[fail] {run_id}: rc={r.returncode}")
                print(r.stderr[-500:])
                n_failed += 1
                continue
        except subprocess.TimeoutExpired:
            print(f"[fail] {run_id}: timeout > 600s")
            n_failed += 1
            continue
        n_done += 1
        elapsed = time.time() - t0
        total_elapsed = time.time() - t_start
        eta_total = total_elapsed / max(1, n_done) * len(runs)
        print(f"[done] {n_done:3}/{len(runs)} {run_id} hash={hash16} pid={pid} ({elapsed:.1f}s, eta {(eta_total - total_elapsed)/60:.1f}m)")

    # Save inventory
    with open(inventory, "w") as f:
        json.dump(inv, f, indent=2)
    print(f"\n[summary] done={n_done} skipped(existing)={n_skipped} failed={n_failed} / {len(runs)} total")
    print(f"[summary] inventory: {inventory}")
    print(f"[summary] elapsed: {(time.time() - t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
