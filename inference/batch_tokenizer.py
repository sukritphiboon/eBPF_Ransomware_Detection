# batch_tokenizer.py
# Batch wrapper around tokenize_event for offline training.
#
# Iterates parquet rows per-PID, maintains per-PID last_read_map + prev_ts,
# and calls inference.tokenizer.tokenize_event() once per row.  This is the
# identical-tokenization-path proof for the thesis claim that training and
# real-time inference share a single code path (tokenize_event).
#
# Each event yields 2 tokens (matches tokenizer.py); parallel per-event
# sizes/opcodes arrays are returned so downstream MBD3 can mask WRITEs and
# sum true byte counts without re-parsing the parquet.

import numpy as np
import pandas as pd

from tokenizer import tokenize_event, remap_opcode


REQUIRED_COLUMNS = [
    "Timestamp", "Process ID", "OpCode",
    "Size (Bytes)", "Offset (Bytes)", "Path Name",
]


def tokenize_parquet_for_pid(df_pid):
    """Tokenize a single PID's events into parallel arrays.

    Rows are sorted by Timestamp and passed one at a time through
    tokenize_event.  last_read_map is scoped to this PID only (matches
    PIDState behaviour in inference/pid_state.py).

    Args:
        df_pid: pandas DataFrame for a single Process ID.  Must contain
            REQUIRED_COLUMNS.

    Returns:
        tokens:  int32 array of length 2 * n_events.
        sizes:   int32 array of length n_events   (per-event Size (Bytes)).
        opcodes: int8  array of length n_events   (model-space, post-remap).
    """
    if len(df_pid) == 0:
        return (np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int8))

    df_sorted = df_pid.sort_values("Timestamp").reset_index(drop=True)

    ts_arr     = df_sorted["Timestamp"].to_numpy(dtype=np.float64)
    op_arr     = df_sorted["OpCode"].to_numpy(dtype=np.int64)
    size_arr   = df_sorted["Size (Bytes)"].to_numpy(dtype=np.int64)
    offset_arr = df_sorted["Offset (Bytes)"].to_numpy(dtype=np.int64)
    path_arr   = df_sorted["Path Name"].astype(str).to_numpy()

    n = len(df_sorted)
    tokens = np.empty(n * 2, dtype=np.int32)
    sizes = np.empty(n, dtype=np.int32)
    opcodes = np.empty(n, dtype=np.int8)

    last_read_map = {}
    prev_ts = float(ts_arr[0])

    for i in range(n):
        ts_sec = float(ts_arr[i])
        model_op = remap_opcode(int(op_arr[i]))
        size = int(size_arr[i])
        offset = int(offset_arr[i])
        path = path_arr[i]

        t1, t2 = tokenize_event(ts_sec, model_op, size, offset,
                                prev_ts, path, last_read_map)
        tokens[2 * i] = t1
        tokens[2 * i + 1] = t2
        sizes[i] = size
        opcodes[i] = model_op
        prev_ts = ts_sec

    return tokens, sizes, opcodes


def tokenize_parquet(df):
    """Tokenize every PID in a DataFrame, returning per-PID tuples.

    Args:
        df: pandas DataFrame with REQUIRED_COLUMNS + 'Process ID' + 'Label'.

    Returns:
        dict[pid] -> (tokens, sizes, opcodes, label).
    """
    need = REQUIRED_COLUMNS + ["Process ID", "Label"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"tokenize_parquet: missing columns {missing}")

    result = {}
    for pid, df_pid in df.groupby("Process ID"):
        # Per-PID label = max() across rows (any malware event → PID is malware).
        # Old behaviour used .iloc[0] which mislabelled PIDs whose pre-execve
        # rows are Label=0 but post-execve rows are Label=1 (e.g., SougoLock).
        label = int(df_pid["Label"].max())
        tokens, sizes, opcodes = tokenize_parquet_for_pid(df_pid)
        result[int(pid)] = (tokens, sizes, opcodes, label)
    return result
