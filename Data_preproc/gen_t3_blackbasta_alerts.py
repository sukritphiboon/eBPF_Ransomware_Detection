"""Generate T3 BlackBasta replay-alert JSONL from LOFO test-fold parquets.

Reuses inference/replay_per_chunk.py's load_checkpoint + tokenisation path
so per-chunk probabilities are bit-identical to the LOFO eval that produced
ML_Pipeline/logs/lofo_merged/BlackBasta.json.

Differs from replay_per_chunk by EARLY-EXITING at the first chunk where
prob >= 0.30 (T3 only needs the first-alert event, not the full timeline).
That keeps wall-clock manageable on the longest parquets (~20M events).

Test-set = all 39 BlackBasta runs (LOFO leaves the family out → every
BlackBasta malware proc is held out for evaluation).

Output line schema (one JSON object per first-alert event):
  {
    "pid": int,
    "family": "BlackBasta",
    "run": "RUN_BlackBasta_SetX_HHMMSS",
    "chunk_id_of_detection": int,
    "time_elapsed_s": float,          # ts_last_alert_chunk - ts_first_chunk0
    "cumulative_write_bytes": int,    # WRITE bytes (model-space) up to alert
    "score": float,                   # sigmoid(logits) at alert chunk
    "threshold": 0.30,
    "n_events_to_alert": int,         # events consumed by alert chunk inclusive
    "label": 1
  }

PIDs that never crossed the threshold get a line with chunk_id_of_detection=null
(BlackBasta LOFO had 0 FN so this should not happen — present for safety).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "inference"))

from inference.replay_per_chunk import load_checkpoint  # noqa: E402
from batch_tokenizer import tokenize_parquet_for_pid    # noqa: E402

FAMILY = "BlackBasta"
THRESHOLD = 0.30
CHUNK_TOKENS = 100
MODEL_WRITE = 1  # post-remap (sensor 1 -> model 1), matches lofo_pipeline.py

CKPT_PATH = PROJECT / "ML_Pipeline" / "logs" / "lofo_merged" / "ckpt" / "BlackBasta_best.pth"
DATASET_GLOB = str(PROJECT / "dataset_final_for_ai" / FAMILY / "RUN_*" / "recording_filtered.parquet")
OUT_PATH = PROJECT / "results" / "vm_test" / "T3_blackbasta_replay_alerts.jsonl"

REQUIRED_COLS = ["Process ID", "Label", "Timestamp", "OpCode",
                 "Size (Bytes)", "Offset (Bytes)", "Path Name"]


def replay_first_alert(model, df_pid: pd.DataFrame, device: torch.device) -> dict:
    """Run chunk loop, return first-alert dict (or null fields if no alert)."""
    df_sorted = df_pid.sort_values("Timestamp").reset_index(drop=True)
    tokens, sizes, opcodes_model = tokenize_parquet_for_pid(df_sorted)
    n_events = len(sizes)
    if n_events == 0:
        return {"chunk_id_of_detection": None, "time_elapsed_s": None,
                "cumulative_write_bytes": None, "score": None,
                "n_events_to_alert": None, "max_prob_overall": 0.0}

    timestamps = df_sorted["Timestamp"].to_numpy(dtype=np.float64)
    ts_first_chunk0 = float(timestamps[0])

    tokens_gpu = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    hidden = None
    cum_write_bytes = 0
    event_idx = 0
    max_prob_overall = 0.0
    chunk_token_step = CHUNK_TOKENS * 2

    with torch.no_grad():
        for chunk_idx, start in enumerate(range(0, tokens_gpu.shape[1], chunk_token_step)):
            chunk = tokens_gpu[:, start:start + chunk_token_step]
            if chunk.shape[1] == 0:
                break
            n_events_this_chunk = chunk.shape[1] // 2

            logits, hidden = model(chunk, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            prob = float(torch.sigmoid(logits).item())
            max_prob_overall = max(max_prob_overall, prob)

            end_idx = min(event_idx + n_events_this_chunk, n_events)
            chunk_sizes = sizes[event_idx:end_idx]
            chunk_model_ops = opcodes_model[event_idx:end_idx]
            cum_write_bytes += int(np.sum(chunk_sizes[chunk_model_ops == MODEL_WRITE]))

            if prob >= THRESHOLD:
                ts_last_alert = float(timestamps[end_idx - 1]) if end_idx > 0 else ts_first_chunk0
                return {
                    "chunk_id_of_detection": int(chunk_idx),
                    "time_elapsed_s": ts_last_alert - ts_first_chunk0,
                    "cumulative_write_bytes": int(cum_write_bytes),
                    "score": prob,
                    "n_events_to_alert": int(end_idx),
                    "max_prob_overall": max_prob_overall,
                }

            event_idx = end_idx

    return {"chunk_id_of_detection": None, "time_elapsed_s": None,
            "cumulative_write_bytes": None, "score": None,
            "n_events_to_alert": None, "max_prob_overall": max_prob_overall}


def main():
    device = torch.device("cpu")
    print(f"[load] ckpt: {CKPT_PATH}", flush=True)
    model, ckpt_cfg = load_checkpoint(CKPT_PATH, device)
    print(f"[load] ckpt_cfg: {ckpt_cfg}", flush=True)

    files = sorted(glob.glob(DATASET_GLOB))
    print(f"[scan] {len(files)} BlackBasta runs", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_alerts = 0
    n_no_alert = 0
    with open(OUT_PATH, "w", encoding="utf-8") as fout:
        for i, fp in enumerate(files, 1):
            run = os.path.basename(os.path.dirname(fp))
            try:
                df = pd.read_parquet(fp, columns=REQUIRED_COLS)
            except Exception as e:
                print(f"  [{i:2d}/{len(files)}] SKIP {run}: read error {e}", flush=True)
                continue
            # Match LOFO _scan_one_file: a (fp,pid) is malware if ANY row has
            # Label==1.  Then tokenize the FULL PID slice (NOT df[Label==1]) so
            # early pre-relabel events are included — this is what trained the
            # model and what compute_mdr_mbd3 saw.
            mw_pids = []
            for pid, grp in df.groupby("Process ID"):
                if grp["Label"].max() > 0:
                    mw_pids.append(int(pid))
            if not mw_pids:
                print(f"  [{i:2d}/{len(files)}] {run}: no malware PIDs", flush=True)
                continue

            for pid in mw_pids:
                df_pid = df[df["Process ID"] == pid]
                alert = replay_first_alert(model, df_pid, device)

                line = {
                    "pid": pid,
                    "family": FAMILY,
                    "run": run,
                    "chunk_id_of_detection": alert["chunk_id_of_detection"],
                    "time_elapsed_s": alert["time_elapsed_s"],
                    "cumulative_write_bytes": alert["cumulative_write_bytes"],
                    "score": alert["score"],
                    "threshold": THRESHOLD,
                    "n_events_to_alert": alert["n_events_to_alert"],
                    "label": 1,
                }
                fout.write(json.dumps(line) + "\n")
                fout.flush()

                if alert["chunk_id_of_detection"] is not None:
                    n_alerts += 1
                    mbd3_kb = alert["cumulative_write_bytes"] / 1024.0
                    print(
                        f"  [{i:2d}/{len(files)}] {run} pid={pid:>5} "
                        f"alert@chunk{alert['chunk_id_of_detection']} "
                        f"score={alert['score']:.4f} "
                        f"MBD3={mbd3_kb:.1f}KB t={alert['time_elapsed_s']:.3f}s "
                        f"n_events={alert['n_events_to_alert']}",
                        flush=True,
                    )
                else:
                    n_no_alert += 1
                    print(
                        f"  [{i:2d}/{len(files)}] {run} pid={pid:>5} "
                        f"NO ALERT  max_prob={alert['max_prob_overall']:.4f}",
                        flush=True,
                    )

    print(f"\n[done] alerts={n_alerts}  no_alert={n_no_alert}", flush=True)
    print(f"[save] {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
