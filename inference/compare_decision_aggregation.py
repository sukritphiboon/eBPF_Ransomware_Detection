"""Tab 4.X — Per-process vs per-chunk decision aggregation (chunk_size=100).

Tests the hypothesis from the thesis draft:

    "Currently we aggregate chunk-level probs to per-process decision via
    streaming max-prob. This ablation switches to per-chunk decision (alert
    when any chunk crosses τ). Sequence context and uLSTM state remain
    identical — only decision aggregation changes."

CHUNK_SIZE is fixed at 100 throughout (no chunk_size ablation here — see
`inference/compare_chunk_vs_event.py` for the supplementary Tab 4.X' that
compares chunk_size ∈ {1, 100}).

Two aggregation views from the same per-chunk timeline:

  1. Per-process — 1 unit per process. Decision = max(prob over chunks) ≥ τ.
     This is the current pipeline behaviour. Confusion matrix counted at
     process level: TP/FN/FP/TN per PID.

  2. Per-chunk — 1 unit per chunk. Decision = chunk prob ≥ τ independently.
     Chunk inherits parent PID's binary label (process-level propagation).
     Confusion matrix counted at chunk level.

Plus an "operator load" view: mean / P95 number of chunks crossing τ per
malware vs benign process (since per-chunk decisions trigger repeatedly,
this measures alert fatigue).

Output:
  results/bench/decision_aggregation.json
  results/bench/decision_aggregation_details.json    — per-chunk records
  results/ch4/table_4X_decision_aggregation.md

CLI:
  python inference/compare_decision_aggregation.py \
      --output-dir results/bench \
      --table-out results/ch4/table_4X_decision_aggregation.md \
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


def eval_parquet(model, parquet_path: Path, threshold: float,
                 device: torch.device, only_label: int,
                 max_events_per_pid: int, min_events_per_pid: int,
                 max_pids_per_parquet: int,
                 rng: random.Random) -> List[dict]:
    """Run replay_pid at chunk_size=100 and capture the full per-chunk
    timeline of (chunk_idx, prob) so the orchestrator can compute both
    aggregation views from one inference pass.
    """
    df = pd.read_parquet(parquet_path, columns=PARQUET_COLS)
    df = df[df["Label"] == only_label]

    out: List[dict] = []
    if len(df) == 0:
        return out

    pid_groups = list(df.groupby("Process ID"))
    if max_pids_per_parquet > 0 and len(pid_groups) > max_pids_per_parquet:
        rng.shuffle(pid_groups)
        pid_groups = pid_groups[:max_pids_per_parquet]

    for pid, df_pid in pid_groups:
        if len(df_pid) < min_events_per_pid:
            continue
        label = int(df_pid["Label"].max())

        df_pid_use = df_pid
        if max_events_per_pid > 0 and len(df_pid) > max_events_per_pid:
            df_pid_use = (df_pid.sort_values("Timestamp")
                          .head(max_events_per_pid))

        t0 = time.perf_counter()
        result = replay_pid(model, df_pid_use,
                            chunk_size_tokens=100,
                            decision_threshold=threshold,
                            device=device)
        elapsed = time.perf_counter() - t0

        chunk_probs = [float(t["prob"]) for t in result["timeline"]]

        out.append({
            "parquet": str(parquet_path.name),
            "pid": int(pid),
            "label": label,
            "n_events": result["n_events_total"],
            "n_chunks": result["n_chunks"],
            "max_prob": result["max_prob"],
            "chunk_probs": chunk_probs,
            "first_alert_chunk": result["first_alert_chunk"],
            "elapsed_sec": elapsed,
        })
    return out


def confusion_metrics(tp: int, fn: int, fp: int, tn: int) -> dict:
    """Return TPR/FPR/precision/recall/F1 from a confusion matrix."""
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "n_units": tp + fn + fp + tn,
        "tpr_pct":  round(tpr * 100, 3),
        "fpr_pct":  round(fpr * 100, 4),
        "precision": round(precision, 4),
        "recall":   round(recall, 4),
        "f1":       round(f1, 4),
    }


def aggregate_per_process(records: List[dict], threshold: float) -> dict:
    """One decision per process via max_prob aggregation."""
    tp = fn = fp = tn = 0
    for r in records:
        pred = 1 if r["max_prob"] >= threshold else 0
        if r["label"] == 1 and pred == 1: tp += 1
        elif r["label"] == 1 and pred == 0: fn += 1
        elif r["label"] == 0 and pred == 1: fp += 1
        else: tn += 1
    return confusion_metrics(tp, fn, fp, tn)


def aggregate_per_chunk(records: List[dict], threshold: float) -> dict:
    """One decision per chunk; chunk inherits parent process's label."""
    tp = fn = fp = tn = 0
    for r in records:
        for p in r["chunk_probs"]:
            pred = 1 if p >= threshold else 0
            if r["label"] == 1 and pred == 1: tp += 1
            elif r["label"] == 1 and pred == 0: fn += 1
            elif r["label"] == 0 and pred == 1: fp += 1
            else: tn += 1
    return confusion_metrics(tp, fn, fp, tn)


def alerts_per_process_stats(records: List[dict], threshold: float) -> dict:
    """For both labels: distribution of n_alerts (chunks crossing τ) per process."""
    mw_alerts: List[int] = []
    bn_alerts: List[int] = []
    for r in records:
        n = sum(1 for p in r["chunk_probs"] if p >= threshold)
        (mw_alerts if r["label"] == 1 else bn_alerts).append(n)

    def stats(xs: List[int]) -> dict:
        if not xs:
            return {"n_procs": 0, "mean": 0.0, "p50": 0, "p95": 0, "max": 0,
                    "n_with_alerts": 0, "frac_with_alerts": 0.0}
        arr = np.array(xs)
        return {
            "n_procs": len(xs),
            "mean": round(float(arr.mean()), 3),
            "p50": int(np.percentile(arr, 50)),
            "p95": int(np.percentile(arr, 95)),
            "max": int(arr.max()),
            "n_with_alerts": int((arr > 0).sum()),
            "frac_with_alerts": round(float((arr > 0).mean()), 4),
        }

    return {"malware": stats(mw_alerts), "benign": stats(bn_alerts)}


def run_one_model(model_name: str, ckpt_path: Path, family: str | None,
                  dataset_root: Path, threshold: float,
                  max_malware_runs: int, max_benign_parquets: int,
                  max_events_per_pid: int, min_events_per_pid: int,
                  max_pids_per_parquet: int,
                  device: torch.device, rng: random.Random) -> Tuple[List[dict], List[dict]]:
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

    mw_records: List[dict] = []
    for i, pq in enumerate(mw_parquets, 1):
        r = eval_parquet(model, pq, threshold, device, only_label=1,
                         max_events_per_pid=max_events_per_pid,
                         min_events_per_pid=min_events_per_pid,
                         max_pids_per_parquet=max_pids_per_parquet, rng=rng)
        mw_records.extend(r)
        print(f"  [mw]  {i}/{len(mw_parquets)}  {pq.parent.name}  "
              f"+{len(r)} PIDs (total {len(mw_records)})", flush=True)

    bn_records: List[dict] = []
    for i, pq in enumerate(bn_parquets, 1):
        r = eval_parquet(model, pq, threshold, device, only_label=0,
                         max_events_per_pid=max_events_per_pid,
                         min_events_per_pid=min_events_per_pid,
                         max_pids_per_parquet=max_pids_per_parquet, rng=rng)
        bn_records.extend(r)
        print(f"  [bn]  {i}/{len(bn_parquets)}  {pq.name}  "
              f"+{len(r)} PIDs (total {len(bn_records)})", flush=True)

    return mw_records, bn_records


def write_markdown_table(rows: List[dict], out_path: Path,
                         threshold: float) -> None:
    lines = [
        "# Table 4.X — Per-process vs per-chunk decision aggregation\n\n",
        f"Single chunk_size=100 inference; threshold = {threshold}. "
        "Per-process aggregation = max-prob over chunks ≥ τ. Per-chunk "
        "aggregation = each chunk independently ≥ τ (chunk inherits "
        "parent process's binary label). Source: "
        "`inference/compare_decision_aggregation.py`.\n\n",
        "## Confusion matrix at each granularity\n\n",
        "| Model | Aggregation | n_units | TP | FN | FP | TN | TPR (%) | "
        "FPR (%) | Precision | F1 |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in rows:
        m = r["metrics"]
        lines.append(
            f"| {r['model']} | {r['aggregation']} | {m['n_units']:,} | "
            f"{m['tp']:,} | {m['fn']:,} | {m['fp']:,} | {m['tn']:,} | "
            f"{m['tpr_pct']} | {m['fpr_pct']} | {m['precision']} | "
            f"{m['f1']} |\n"
        )

    lines.append("\n## Operator load — alerts per process (per-chunk decision)\n\n")
    lines.append(
        "When chunks decide independently, a single malware/benign process can\n"
        "produce many alerts. The table below summarises that distribution.\n\n"
    )
    lines.append(
        "| Model | Label | n_procs | mean alerts/proc | P50 | P95 | max | "
        "% procs with ≥ 1 alert |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for r in rows:
        if r["aggregation"] != "per_chunk":
            continue
        for lbl in ("malware", "benign"):
            a = r["alerts_per_proc"][lbl]
            lines.append(
                f"| {r['model']} | {lbl} | {a['n_procs']:,} | {a['mean']} | "
                f"{a['p50']} | {a['p95']} | {a['max']} | "
                f"{a['frac_with_alerts']*100:.2f}% |\n"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[save] {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path,
                        default=PROJECT / "dataset_final_for_ai")
    parser.add_argument("--output-json", type=Path,
                        default=PROJECT / "results/bench/decision_aggregation.json")
    parser.add_argument("--details-json", type=Path,
                        default=PROJECT / "results/bench/decision_aggregation_details.json")
    parser.add_argument("--table-out", type=Path,
                        default=PROJECT / "results/ch4/table_4X_decision_aggregation.md")
    parser.add_argument("--max-malware-runs", type=int, default=30)
    parser.add_argument("--max-benign-parquets", type=int, default=20)
    parser.add_argument("--max-events-per-pid", type=int, default=20000)
    parser.add_argument("--min-events-per-pid", type=int, default=5)
    parser.add_argument("--max-pids-per-parquet", type=int, default=40)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    device = torch.device(args.device)

    selected = DEFAULT_MODELS
    if args.models:
        wanted = set(args.models)
        selected = [m for m in DEFAULT_MODELS if m[0] in wanted]

    max_mw = args.max_malware_runs if args.max_malware_runs > 0 else 10**9
    max_bn = args.max_benign_parquets if args.max_benign_parquets > 0 else 10**9

    rows: List[dict] = []
    details: List[dict] = []
    t0 = time.perf_counter()
    for name, ckpt, family in selected:
        ckpt_path = (PROJECT / ckpt) if not Path(ckpt).is_absolute() else Path(ckpt)
        if not ckpt_path.exists():
            print(f"[warn] skipping {name}: ckpt not found at {ckpt_path}",
                  flush=True)
            continue
        mw_records, bn_records = run_one_model(
            name, ckpt_path, family, args.dataset_root, args.threshold,
            max_mw, max_bn, args.max_events_per_pid,
            args.min_events_per_pid, args.max_pids_per_parquet,
            device, rng)
        all_records = mw_records + bn_records

        per_proc = aggregate_per_process(all_records, args.threshold)
        per_chunk = aggregate_per_chunk(all_records, args.threshold)
        alerts_stats = alerts_per_process_stats(all_records, args.threshold)

        rows.append({"model": name, "aggregation": "per_process",
                     "metrics": per_proc, "alerts_per_proc": None})
        rows.append({"model": name, "aggregation": "per_chunk",
                     "metrics": per_chunk, "alerts_per_proc": alerts_stats})

        print(f"  [per_process] TPR={per_proc['tpr_pct']}%  "
              f"FPR={per_proc['fpr_pct']}%  F1={per_proc['f1']}", flush=True)
        print(f"  [per_chunk  ] TPR={per_chunk['tpr_pct']}%  "
              f"FPR={per_chunk['fpr_pct']}%  F1={per_chunk['f1']}", flush=True)
        print(f"  [alerts/MW ] mean={alerts_stats['malware']['mean']}  "
              f"P95={alerts_stats['malware']['p95']}  "
              f"max={alerts_stats['malware']['max']}", flush=True)
        print(f"  [alerts/BN ] mean={alerts_stats['benign']['mean']}  "
              f"P95={alerts_stats['benign']['p95']}  "
              f"max={alerts_stats['benign']['max']}", flush=True)

        # Stash compact per-PID records (no full timeline — bytes only)
        for r in all_records:
            details.append({
                "model": name,
                "pid": r["pid"],
                "parquet": r["parquet"],
                "label": r["label"],
                "n_chunks": r["n_chunks"],
                "max_prob": r["max_prob"],
                "n_chunks_above_threshold": sum(1 for p in r["chunk_probs"]
                                                if p >= args.threshold),
            })

    elapsed = time.perf_counter() - t0
    out = {
        "config": {
            "threshold": args.threshold,
            "chunk_size_tokens": 100,
            "device": args.device,
            "seed": args.seed,
            "max_malware_runs": args.max_malware_runs,
            "max_benign_parquets": args.max_benign_parquets,
            "max_events_per_pid": args.max_events_per_pid,
            "max_pids_per_parquet": args.max_pids_per_parquet,
            "dataset_root": str(args.dataset_root),
            "wall_clock_sec": round(elapsed, 1),
        },
        "results": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] {args.output_json}  ({elapsed:.0f}s total)", flush=True)

    args.details_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.details_json, "w", encoding="utf-8") as f:
        json.dump({"config": out["config"], "records": details}, f, indent=1)
    print(f"[save] {args.details_json}  ({len(details)} records)", flush=True)

    write_markdown_table(rows, args.table_out, args.threshold)


if __name__ == "__main__":
    main()
