"""Per-chunk replay tool: emit timeline of (prob, cumulative bytes, opcode mix)
for one or more PIDs from a recording_filtered.parquet, using a trained LOFO
checkpoint.

Use cases (Chapter 4 figures):
  Fig 4.3  BlackBasta encryption-dominant trace
  Fig 4.4  Guunra rename-dominant trace
  Fig 4.5  Nitrogen bimodal trace
  Fig 4.6  MBD3 CDF (run over many runs, aggregate)
  Fig 4.7  Bytes-to-detection histogram
  Fig 4.8  Akira 0ee1d284 vs Akira-mean

This tool reuses inference.batch_tokenizer.tokenize_parquet_for_pid
and the chunk-by-chunk inference loop from
ML_Pipeline/training/lofo_pipeline._compute_mdr_mbd3 — verifying that
training-time and replay-time tokenisation/inference paths are bit-identical.

Output JSON schema:
{
  "ckpt": "...",
  "parquet": "...",
  "family": "...",
  "run_id": "...",
  "chunk_size_tokens": 100,
  "decision_threshold": 0.30,
  "pids": {
     "<pid>": {
        "label": 0 or 1,
        "process_name": "...",
        "n_events_total": int,
        "n_chunks": int,
        "max_prob": float,
        "first_alert_chunk": int or null,
        "first_alert_write_bytes": int or null,
        "mbd3_kb": float or null,
        "timeline": [
            {"chunk": 0, "n_events": 50, "prob": ...,
             "cum_write_bytes": ..., "cum_read_bytes": ...,
             "ops": {"WRITE": ..., "READ": ..., "RENAME": ...}},
            ...
        ]
     }
  }
}

CLI:
  python inference/replay_per_chunk.py \
      --ckpt ML_Pipeline/logs/logo_merged/ckpt/BlackBasta_best.pth \
      --parquet dataset_final_for_ai/BlackBasta/RUN_BlackBasta_Set1_035144/recording_filtered.parquet \
      --out results/replay/BlackBasta/RUN_BlackBasta_Set1_035144.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Local imports — assumes script run from project root, or via -m
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))   # for tokenizer + batch_tokenizer

from batch_tokenizer import tokenize_parquet_for_pid
from model_loader import Clear_uLSTM


# Opcodes (must match lofo_pipeline.py)
SENSOR_WRITE = 1
SENSOR_READ = 2
SENSOR_RENAME = 5
MODEL_WRITE = 1   # post-remap (sensor 1 → model 1)
MODEL_READ = 0    # post-remap (sensor 2 → model 0)


def load_checkpoint(ckpt_path: Path, device: torch.device):
    """Load checkpoint into a Clear_uLSTM model.

    Falls back to inferring config from state_dict shapes if the checkpoint
    has no 'config' key (older LOFO ckpts).
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) or {}
    model = Clear_uLSTM(
        vocab_size=cfg.get("vocab_size", 1024),
        embed_dim=cfg.get("embed_dim", 128),
        hidden_size=cfg.get("hidden_size", 64),
    )
    state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model, cfg


def replay_pid(
    model,
    df_pid: pd.DataFrame,
    *,
    chunk_size_tokens: int = 100,
    decision_threshold: float = 0.30,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Replay a single PID through the model and return its timeline."""
    # Tokenise (same code path as lofo_pipeline training)
    tokens, sizes, opcodes_model = tokenize_parquet_for_pid(df_pid)
    n_events = len(sizes)

    if n_events == 0:
        return {
            "n_events_total": 0,
            "n_chunks": 0,
            "max_prob": 0.0,
            "first_alert_chunk": None,
            "first_alert_write_bytes": None,
            "mbd3_kb": None,
            "timeline": [],
        }

    # Per-event sensor-space opcodes (for opcode_mix display, NOT the LSTM input)
    df_sorted = df_pid.sort_values("Timestamp").reset_index(drop=True)
    sensor_ops = df_sorted["OpCode"].to_numpy(dtype=np.int64)
    timestamps = df_sorted["Timestamp"].to_numpy(dtype=np.float64)

    tokens_gpu = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    hidden = None
    timeline = []
    cum_write_bytes = 0
    cum_read_bytes = 0
    event_idx = 0
    max_prob = 0.0
    first_alert_chunk = None
    first_alert_bytes = None

    chunk_token_step = chunk_size_tokens * 2   # 1 event = 2 tokens

    with torch.no_grad():
        for chunk_idx, start in enumerate(range(0, tokens_gpu.shape[1], chunk_token_step)):
            chunk = tokens_gpu[:, start:start + chunk_token_step]
            if chunk.shape[1] == 0:
                break
            n_events_this_chunk = chunk.shape[1] // 2

            logits, hidden = model(chunk, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            prob = float(torch.sigmoid(logits).item())
            max_prob = max(max_prob, prob)

            end_idx = min(event_idx + n_events_this_chunk, n_events)
            chunk_sizes = sizes[event_idx:end_idx]
            chunk_model_ops = opcodes_model[event_idx:end_idx]
            chunk_sensor_ops = sensor_ops[event_idx:end_idx]
            ts_first = float(timestamps[event_idx]) if event_idx < n_events else None
            ts_last = float(timestamps[end_idx - 1]) if end_idx > 0 else None

            # Chunk byte accounting (model-space WRITE/READ)
            write_mask = chunk_model_ops == MODEL_WRITE
            read_mask = chunk_model_ops == MODEL_READ
            chunk_write_bytes = int(np.sum(chunk_sizes[write_mask]))
            chunk_read_bytes = int(np.sum(chunk_sizes[read_mask]))
            cum_write_bytes += chunk_write_bytes
            cum_read_bytes += chunk_read_bytes

            # Opcode mix (sensor-space — for human readability in figures)
            ops = {
                "WRITE": int(np.sum(chunk_sensor_ops == SENSOR_WRITE)),
                "READ": int(np.sum(chunk_sensor_ops == SENSOR_READ)),
                "RENAME": int(np.sum(chunk_sensor_ops == SENSOR_RENAME)),
                "OTHER": int(np.sum(
                    (chunk_sensor_ops != SENSOR_WRITE)
                    & (chunk_sensor_ops != SENSOR_READ)
                    & (chunk_sensor_ops != SENSOR_RENAME)
                )),
            }

            timeline.append({
                "chunk": chunk_idx,
                "n_events": int(end_idx - event_idx),
                "ts_first": ts_first,
                "ts_last": ts_last,
                "prob": prob,
                "cum_write_bytes": cum_write_bytes,
                "cum_read_bytes": cum_read_bytes,
                "chunk_write_bytes": chunk_write_bytes,
                "chunk_read_bytes": chunk_read_bytes,
                "ops": ops,
            })

            if first_alert_chunk is None and prob >= decision_threshold:
                first_alert_chunk = chunk_idx
                first_alert_bytes = cum_write_bytes

            event_idx = end_idx

    mbd3_kb = first_alert_bytes / 1024.0 if first_alert_bytes is not None else None

    return {
        "n_events_total": int(n_events),
        "n_chunks": len(timeline),
        "max_prob": max_prob,
        "first_alert_chunk": first_alert_chunk,
        "first_alert_write_bytes": first_alert_bytes,
        "mbd3_kb": mbd3_kb,
        "timeline": timeline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True,
                        help="Path to .pth LOFO/final-model checkpoint")
    parser.add_argument("--parquet", type=Path, required=True,
                        help="Path to recording_filtered.parquet")
    parser.add_argument("--out", type=Path, required=True,
                        help="Output JSON path")
    parser.add_argument("--pid", type=int, default=None,
                        help="Replay only this PID (default: all malware-labeled PIDs)")
    parser.add_argument("--include-benign", action="store_true",
                        help="Also replay Label==0 PIDs (default: malware only)")
    parser.add_argument("--chunk-size", type=int, default=100,
                        help="Tokens per chunk (default 100, matches training)")
    parser.add_argument("--threshold", type=float, default=0.30,
                        help="Decision threshold (default 0.30, matches training)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[load] checkpoint: {args.ckpt}", flush=True)
    model, ckpt_cfg = load_checkpoint(args.ckpt, device)

    print(f"[load] parquet:    {args.parquet}", flush=True)
    cols = ["Process ID", "Label", "Timestamp", "OpCode",
            "Size (Bytes)", "Offset (Bytes)", "Path Name"]
    df = pd.read_parquet(args.parquet, columns=cols)

    # Family + run id from the parquet path
    parts = args.parquet.parts
    try:
        family = parts[parts.index("dataset_final_for_ai") + 1]
        run_id = parts[parts.index("dataset_final_for_ai") + 2]
    except (ValueError, IndexError):
        family = "?"
        run_id = args.parquet.parent.name

    out_data = {
        "ckpt": str(args.ckpt),
        "parquet": str(args.parquet),
        "family": family,
        "run_id": run_id,
        "chunk_size_tokens": args.chunk_size,
        "decision_threshold": args.threshold,
        "pids": {},
    }

    # Decide which PIDs to replay
    if args.pid is not None:
        pid_groups = [(args.pid, df[df["Process ID"] == args.pid])]
    else:
        if args.include_benign:
            pid_groups = list(df.groupby("Process ID"))
        else:
            mw_df = df[df["Label"] == 1]
            pid_groups = list(mw_df.groupby("Process ID"))

    print(f"[replay] {len(pid_groups)} PID(s) to replay", flush=True)

    for pid, df_pid in pid_groups:
        if len(df_pid) == 0:
            continue
        label = int(df_pid["Label"].iloc[0])
        result = replay_pid(
            model, df_pid,
            chunk_size_tokens=args.chunk_size,
            decision_threshold=args.threshold,
            device=device,
        )
        result["label"] = label
        out_data["pids"][str(int(pid))] = result
        first = result["first_alert_chunk"]
        mark = (
            f"first_alert@chunk{first}, MBD3={result['mbd3_kb']:.1f}KB"
            if first is not None else "no alert"
        )
        print(f"  pid={pid:>6}  label={label}  events={result['n_events_total']:>10,} "
              f"chunks={result['n_chunks']:>4} max_prob={result['max_prob']:.4f}  {mark}",
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=1)
    print(f"\n[save] {args.out}", flush=True)


if __name__ == "__main__":
    main()
