"""Compare per-event (chunk_size=1) vs per-chunk (chunk_size=100) detection
for the Final model + 3 LOFO models (Akira, SougoLock, HelloKitty).

Reuses `replay_pid()` from replay_per_chunk.py as the single source of truth
for the inference loop — the only difference between conditions is the
`chunk_size_tokens` parameter.

Output:
  results/bench/per_event_vs_chunk100.json   — full metric dump per (model, chunk_size)
  results/ch4/table_4X_per_event_comparison.md — markdown table for thesis Ch4

CLI:
  python inference/compare_chunk_vs_event.py \
      --output-dir results/bench \
      --table-out results/ch4/table_4X_per_event_comparison.md \
      --max-malware-runs 30 --max-benign-parquets 20 \
      --seed 42 --device cpu
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

from replay_per_chunk import replay_pid, load_checkpoint  # noqa: E402


# (model_name, ckpt_path, malware_family_glob_or_None)
# None means sample across all 14 families (Final-model case).
DEFAULT_MODELS = [
    ("Final",      "models/clear_ulstm_merged_final.pth",                       None),
    ("Akira",      "ML_Pipeline/logs/lofo_merged/ckpt/Akira_best.pth",           "Akira"),
    ("SougoLock",  "ML_Pipeline/logs/lofo_merged/ckpt/SougoLock_best.pth",       "SougoLock"),
    ("HelloKitty", "ML_Pipeline/logs/lofo_merged/ckpt/HelloKitty_best.pth",      "HelloKitty"),
]

PARQUET_COLS = ["Process ID", "Label", "Timestamp", "OpCode",
                "Size (Bytes)", "Offset (Bytes)", "Path Name"]


def select_malware_parquets(dataset_root: Path, family: str | None,
                            n: int, rng: random.Random) -> List[Path]:
    """Return up to n malware parquet paths.

    family=None  → sample across all 14 families (for Final model).
    family=<F>   → all runs of family F (for LOFO model evaluated on its
                   held-out family).
    """
    if family is None:
        exclude = {"Benign_Only"}
        family_dirs = [d for d in dataset_root.iterdir()
                       if d.is_dir() and d.name not in exclude]
        all_runs: List[Path] = []
        for fdir in sorted(family_dirs):
            for run in sorted(fdir.iterdir()):
                pq = run / "recording_filtered.parquet"
                if pq.exists():
                    all_runs.append(pq)
        rng.shuffle(all_runs)
        return all_runs[:n]

    fdir = dataset_root / family
    runs = []
    for run in sorted(fdir.iterdir()):
        pq = run / "recording_filtered.parquet"
        if pq.exists():
            runs.append(pq)
    rng.shuffle(runs)
    return runs[:n]


def select_benign_parquets(dataset_root: Path, n: int,
                           rng: random.Random) -> List[Path]:
    benign_dir = dataset_root / "Benign_Only"
    files = sorted(benign_dir.glob("*.parquet"))
    rng.shuffle(files)
    return files[:n]


def eval_parquet(model, parquet_path: Path, chunk_size: int,
                 threshold: float, device: torch.device,
                 include_benign: bool, only_label: int | None = None,
                 max_events_per_pid: int = 0,
                 min_events_per_pid: int = 5,
                 max_pids_per_parquet: int = 0,
                 rng: random.Random | None = None
                 ) -> List[dict]:
    """Run replay_pid() over every PID in a parquet.

    only_label=1 → malware PIDs only (TP/FN target)
    only_label=0 → benign PIDs only (FP/TN target)
    None         → all PIDs

    max_events_per_pid: 0 = no cap. Sequences longer than this are truncated
        to the first N events. Matches training-time behaviour for MBD3 ↗
        early-detection metric (detection beyond first 50K events is rare).
    min_events_per_pid: skip PIDs with fewer than this many events (matches
        lofo_pipeline.py:471 filter).
    max_pids_per_parquet: 0 = no cap. Sample N PIDs uniformly per parquet.
    """
    df = pd.read_parquet(parquet_path, columns=PARQUET_COLS)
    if only_label is not None:
        df = df[df["Label"] == only_label]

    out: List[dict] = []
    if len(df) == 0:
        return out

    pid_groups = list(df.groupby("Process ID"))
    if max_pids_per_parquet > 0 and len(pid_groups) > max_pids_per_parquet:
        if rng is None:
            rng = random.Random(0)
        rng.shuffle(pid_groups)
        pid_groups = pid_groups[:max_pids_per_parquet]

    for pid, df_pid in pid_groups:
        if len(df_pid) < min_events_per_pid:
            continue
        label = int(df_pid["Label"].max())
        # Skip benign PIDs unless explicitly requested
        if not include_benign and label == 0:
            continue

        # Truncate by timestamp order to keep prefix events
        df_pid_use = df_pid
        if max_events_per_pid > 0 and len(df_pid) > max_events_per_pid:
            df_pid_use = (df_pid.sort_values("Timestamp")
                          .head(max_events_per_pid))

        t0 = time.perf_counter()
        result = replay_pid(model, df_pid_use,
                            chunk_size_tokens=chunk_size,
                            decision_threshold=threshold,
                            device=device)
        elapsed = time.perf_counter() - t0
        out.append({
            "parquet": str(parquet_path),
            "pid": int(pid),
            "label": label,
            "n_events": result["n_events_total"],
            "n_events_raw": int(len(df_pid)),
            "truncated": int(len(df_pid) > max_events_per_pid > 0),
            "max_prob": result["max_prob"],
            "first_alert_chunk": result["first_alert_chunk"],
            "first_alert_write_bytes": result["first_alert_write_bytes"],
            "mbd3_kb": result["mbd3_kb"],
            "elapsed_sec": elapsed,
        })
    return out


def aggregate(mw_results: List[dict], benign_results: List[dict]) -> dict:
    """Compute Tab 4.X metrics from per-PID per-process results."""
    # Malware: TP / FN / MBD3
    detected = [r for r in mw_results if r["first_alert_chunk"] is not None]
    missed = [r for r in mw_results if r["first_alert_chunk"] is None]
    tp = len(detected)
    fn = len(missed)
    mdr = fn / (tp + fn) * 100 if (tp + fn) > 0 else 0.0

    mbd3_values = [r["mbd3_kb"] for r in detected if r["mbd3_kb"] is not None]
    mbd3_p75 = float(np.percentile(mbd3_values, 75)) if mbd3_values else None
    mbd3_p95 = float(np.percentile(mbd3_values, 95)) if mbd3_values else None
    mbd3_median = float(np.percentile(mbd3_values, 50)) if mbd3_values else None

    # Benign: FP rate
    fp = sum(1 for r in benign_results if r["first_alert_chunk"] is not None)
    tn = len(benign_results) - fp
    fp_rate = fp / len(benign_results) * 100 if benign_results else 0.0

    # Throughput: total events / total elapsed across all evaluated PIDs.
    all_results = mw_results + benign_results
    total_events = sum(r["n_events"] for r in all_results)
    total_elapsed = sum(r["elapsed_sec"] for r in all_results)
    throughput = total_events / total_elapsed if total_elapsed > 0 else 0.0
    latency_ms_per_event = (total_elapsed / total_events * 1000.0
                            if total_events > 0 else 0.0)

    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "mdr_pct": round(mdr, 3),
        "fp_rate_pct": round(fp_rate, 3),
        "mbd3_p75_kb": mbd3_p75,
        "mbd3_p95_kb": mbd3_p95,
        "mbd3_median_kb": mbd3_median,
        "n_malware_procs": len(mw_results),
        "n_benign_procs": len(benign_results),
        "total_events": int(total_events),
        "total_elapsed_sec": round(total_elapsed, 3),
        "throughput_events_per_sec": round(throughput, 1),
        "latency_ms_per_event": round(latency_ms_per_event, 4),
    }


def run_one_model(model_name: str, ckpt_path: Path, family: str | None,
                  dataset_root: Path, chunk_sizes: List[int],
                  max_malware_runs: int, max_benign_parquets: int,
                  threshold: float, device: torch.device,
                  rng: random.Random,
                  max_events_per_pid: int,
                  min_events_per_pid: int,
                  max_pids_per_parquet: int,
                  details_acc: List[dict] | None = None) -> List[dict]:
    print(f"\n{'=' * 70}\n[model] {model_name}  ckpt={ckpt_path}\n"
          f"        family={family or '(sample across all)'}\n{'=' * 70}",
          flush=True)
    model, _ = load_checkpoint(ckpt_path, device)

    mw_parquets = select_malware_parquets(dataset_root, family,
                                          max_malware_runs, rng)
    bn_parquets = select_benign_parquets(dataset_root, max_benign_parquets,
                                         rng)
    print(f"[select] malware parquets: {len(mw_parquets)}  "
          f"benign parquets: {len(bn_parquets)}", flush=True)

    rows: List[dict] = []
    for chunk_size in chunk_sizes:
        print(f"\n--- chunk_size={chunk_size} ---", flush=True)
        mw_results: List[dict] = []
        for i, pq in enumerate(mw_parquets, 1):
            r = eval_parquet(model, pq, chunk_size, threshold, device,
                             include_benign=False, only_label=1,
                             max_events_per_pid=max_events_per_pid,
                             min_events_per_pid=min_events_per_pid,
                             max_pids_per_parquet=max_pids_per_parquet,
                             rng=rng)
            mw_results.extend(r)
            print(f"  [mw]  {i}/{len(mw_parquets)}  {pq.parent.name}  "
                  f"+{len(r)} PIDs (total {len(mw_results)})", flush=True)
        bn_results: List[dict] = []
        for i, pq in enumerate(bn_parquets, 1):
            r = eval_parquet(model, pq, chunk_size, threshold, device,
                             include_benign=True, only_label=0,
                             max_events_per_pid=max_events_per_pid,
                             min_events_per_pid=min_events_per_pid,
                             max_pids_per_parquet=max_pids_per_parquet,
                             rng=rng)
            bn_results.extend(r)
            print(f"  [bn]  {i}/{len(bn_parquets)}  {pq.name}  "
                  f"+{len(r)} PIDs (total {len(bn_results)})", flush=True)

        agg = aggregate(mw_results, bn_results)
        agg["model"] = model_name
        agg["chunk_size"] = chunk_size
        agg["ckpt"] = str(ckpt_path)
        agg["family"] = family
        print(f"  [agg] MDR={agg['mdr_pct']}% FP={agg['fp_rate_pct']}% "
              f"MBD3_P75={agg['mbd3_p75_kb']} KB  "
              f"throughput={agg['throughput_events_per_sec']:,.0f} ev/s",
              flush=True)
        rows.append(agg)

        # Stash per-PID records for downstream threshold-sweep plotting.
        if details_acc is not None:
            for r in mw_results + bn_results:
                details_acc.append({
                    "model": model_name,
                    "chunk_size": chunk_size,
                    "label": r["label"],
                    "max_prob": r["max_prob"],
                    "n_events": r["n_events"],
                    "mbd3_kb": r["mbd3_kb"],
                })
    return rows


def write_markdown_table(rows: List[dict], out_path: Path) -> None:
    """Write a Ch4-ready markdown table."""
    header = (
        "| Model | Chunk size | n_MW | n_BN | MDR (%) | MBD3 P75 (KB) | "
        "MBD3 P95 (KB) | FP rate (%) | Latency (ms/event) | "
        "Throughput (ev/s) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for r in rows:
        p75 = f"{r['mbd3_p75_kb']:.1f}" if r["mbd3_p75_kb"] is not None else "—"
        p95 = f"{r['mbd3_p95_kb']:.1f}" if r["mbd3_p95_kb"] is not None else "—"
        lines.append(
            f"| {r['model']} | {r['chunk_size']} | {r['n_malware_procs']} | "
            f"{r['n_benign_procs']} | {r['mdr_pct']} | {p75} | {p95} | "
            f"{r['fp_rate_pct']} | {r['latency_ms_per_event']:.4f} | "
            f"{r['throughput_events_per_sec']:,.0f} |\n"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Table 4.X — Per-event vs per-chunk detection\n\n")
        f.write("Threshold fixed at 0.30 for both conditions. "
                "Generated by `inference/compare_chunk_vs_event.py`.\n\n")
        f.writelines(lines)
    print(f"[save] {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path,
                        default=PROJECT / "dataset_final_for_ai")
    parser.add_argument("--output-json", type=Path,
                        default=PROJECT / "results/bench/per_event_vs_chunk100.json")
    parser.add_argument("--details-json", type=Path,
                        default=PROJECT / "results/bench/per_event_vs_chunk100_details.json",
                        help="Per-PID max_prob records (used by sweep plot)")
    parser.add_argument("--table-out", type=Path,
                        default=PROJECT / "results/ch4/table_4X_per_event_comparison.md")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[1, 100])
    parser.add_argument("--max-malware-runs", type=int, default=30,
                        help="Per model — caps how many parquets to scan "
                             "(use --max-malware-runs 0 for all)")
    parser.add_argument("--max-benign-parquets", type=int, default=20)
    parser.add_argument("--max-events-per-pid", type=int, default=50000,
                        help="Truncate PID event sequences to this prefix "
                             "(default 50000). Set 0 to disable.")
    parser.add_argument("--min-events-per-pid", type=int, default=5,
                        help="Skip PIDs with fewer than N events (matches "
                             "lofo_pipeline filter).")
    parser.add_argument("--max-pids-per-parquet", type=int, default=50,
                        help="Sample at most N PIDs per parquet (default 50, "
                             "0 disables sampling). Heavy benign parquets have "
                             "~3,700 PIDs; sampling caps the per-parquet cost.")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=None,
                        help="Restrict to these model names (default: all four)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    device = torch.device(args.device)

    selected = DEFAULT_MODELS
    if args.models:
        wanted = set(args.models)
        selected = [m for m in DEFAULT_MODELS if m[0] in wanted]

    # Use sentinel 0 = no cap → very large number
    max_mw = args.max_malware_runs if args.max_malware_runs > 0 else 10**9
    max_bn = args.max_benign_parquets if args.max_benign_parquets > 0 else 10**9

    all_rows: List[dict] = []
    details: List[dict] = []
    t0 = time.perf_counter()
    for name, ckpt, family in selected:
        ckpt_path = (PROJECT / ckpt) if not Path(ckpt).is_absolute() else Path(ckpt)
        if not ckpt_path.exists():
            print(f"[warn] skipping {name}: ckpt not found at {ckpt_path}",
                  flush=True)
            continue
        rows = run_one_model(name, ckpt_path, family, args.dataset_root,
                             args.chunk_sizes, max_mw, max_bn,
                             args.threshold, device, rng,
                             max_events_per_pid=args.max_events_per_pid,
                             min_events_per_pid=args.min_events_per_pid,
                             max_pids_per_parquet=args.max_pids_per_parquet,
                             details_acc=details)
        all_rows.extend(rows)

    elapsed = time.perf_counter() - t0
    out = {
        "config": {
            "chunk_sizes": args.chunk_sizes,
            "threshold": args.threshold,
            "device": args.device,
            "seed": args.seed,
            "max_malware_runs": args.max_malware_runs,
            "max_benign_parquets": args.max_benign_parquets,
            "max_events_per_pid": args.max_events_per_pid,
            "min_events_per_pid": args.min_events_per_pid,
            "max_pids_per_parquet": args.max_pids_per_parquet,
            "dataset_root": str(args.dataset_root),
            "wall_clock_sec": round(elapsed, 1),
        },
        "results": all_rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] {args.output_json}  ({elapsed:.0f}s total)", flush=True)

    args.details_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.details_json, "w", encoding="utf-8") as f:
        json.dump({"config": out["config"], "records": details}, f, indent=1)
    print(f"[save] {args.details_json}  ({len(details)} records)", flush=True)

    write_markdown_table(all_rows, args.table_out)


if __name__ == "__main__":
    main()
