# batch_tokenizer_clear.py
# Batch wrapper around tokenize_event_clear for offline training.
#
# Reads pre-computed WaR_clear / RaR_clear columns from the parquet when
# present (Q2=y: Config.war_clear=True expects the columns).  If missing,
# raises ValueError with a clear message (Q1=a, fail-loud).  This avoids
# silently mixing CLEAR-faithful and legacy semantics.
#
# Pre-compute the columns with:
#   python Data_preproc/precompute_war_rar_clear.py --input-dir ... --output-dir ...

import numpy as np

from tokenizer_clear import remap_opcode


REQUIRED_COLUMNS = [
    "Timestamp", "Process ID", "OpCode",
    "Size (Bytes)", "Offset (Bytes)", "Path Name",
    "WaR_clear", "RaR_clear",
]


def tokenize_parquet_for_pid(df_pid):
    """Tokenize a single PID's events using pre-computed CLEAR-faithful WaR/RaR.

    Reads WaR_clear / RaR_clear columns directly from df_pid (no recomputation).
    Raises ValueError if either column is missing — caller must Add Data the
    war_clear-precomputed dataset, not the raw v478 dataset.

    Args:
        df_pid: pandas DataFrame for a single Process ID.  Must contain
            REQUIRED_COLUMNS (including WaR_clear, RaR_clear).

    Returns:
        tokens:  int32 array of length 2 * n_events.
        sizes:   int32 array of length n_events.
        opcodes: int8  array of length n_events (model-space, post-remap).
    """
    if len(df_pid) == 0:
        return (np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int8))

    missing = [c for c in ("WaR_clear", "RaR_clear") if c not in df_pid.columns]
    if missing:
        raise ValueError(
            f"batch_tokenizer_clear: parquet missing pre-computed columns "
            f"{missing}.  Use a war_clear-precomputed dataset built by "
            f"Data_preproc/precompute_war_rar_clear.py, or set "
            f"Config.war_clear=False to use the legacy tokenizer."
        )

    df_sorted = df_pid.sort_values("Timestamp").reset_index(drop=True)

    ts_arr     = df_sorted["Timestamp"].to_numpy(dtype=np.float64)
    op_arr     = df_sorted["OpCode"].to_numpy(dtype=np.int64)
    size_arr   = df_sorted["Size (Bytes)"].to_numpy(dtype=np.int64)
    offset_arr = df_sorted["Offset (Bytes)"].to_numpy(dtype=np.int64)
    war_arr    = df_sorted["WaR_clear"].to_numpy(dtype=np.int8)
    rar_arr    = df_sorted["RaR_clear"].to_numpy(dtype=np.int8)

    n = len(df_sorted)
    tokens = np.empty(n * 2, dtype=np.int32)
    sizes = np.empty(n, dtype=np.int32)
    opcodes = np.empty(n, dtype=np.int8)

    prev_ts = float(ts_arr[0])
    import math

    for i in range(n):
        ts_sec = float(ts_arr[i])
        model_op = remap_opcode(int(op_arr[i]))
        size = int(size_arr[i])
        offset = int(offset_arr[i])
        war = int(war_arr[i]) & 1
        rar = int(rar_arr[i]) & 1

        # Inline tokenize_event logic (avoid the recompute path entirely).
        lapse = ts_sec - prev_ts
        if lapse < 0:
            lapse = 0.0
        delta_t = min(int(math.log2(lapse * 1000.0 + 1.0)), 15)
        size_q = min(int(math.log2(float(size) + 1.0)), 15)
        opcode_q = min(model_op, 1)

        offset_pages = int(offset / 4096)
        offset_msb = (offset_pages >> 2) & 0xF
        offset_lsb = offset_pages & 0x3

        rename_flag = 1 if model_op == 5 else 0
        auxiliary = ((rename_flag << 2) | (war << 1) | rar) & 0x7

        token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
        token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

        tokens[2 * i] = token1
        tokens[2 * i + 1] = token2
        sizes[i] = size
        opcodes[i] = model_op
        prev_ts = ts_sec

    return tokens, sizes, opcodes
