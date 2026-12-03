"""Bit-exact equivalence test: batch_tokenizer vs per-event tokenize_event.

Builds a 1000-event mixed-opcode fixture (READ/WRITE/RENAME across multiple
files and PIDs), tokenises via:
  (a) batch_tokenizer.tokenize_parquet_for_pid (and tokenize_parquet)
  (b) a reference loop that calls tokenize_event directly, with the same
      per-PID last_read_map and prev_ts book-keeping

then asserts the two outputs are bit-exact equal for every PID.

Run:
    python inference/tests/test_batch_tokenizer.py
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
INFERENCE = os.path.dirname(HERE)
sys.path.insert(0, INFERENCE)

from tokenizer import tokenize_event, remap_opcode  # noqa: E402
from batch_tokenizer import (                        # noqa: E402
    tokenize_parquet,
    tokenize_parquet_for_pid,
)


SENSOR_READ = 2
SENSOR_WRITE = 1
SENSOR_RENAME = 5


def make_fixture(n_events=1000, seed=42):
    rng = np.random.default_rng(seed)

    pids = rng.choice([1001, 1002, 1003], size=n_events)
    paths = rng.choice(
        ["/home/a.bin", "/home/b.bin", "/home/c.bin", "/tmp/x", "/tmp/y"],
        size=n_events,
    )
    opcodes = rng.choice(
        [SENSOR_READ, SENSOR_WRITE, SENSOR_RENAME],
        size=n_events,
        p=[0.45, 0.45, 0.10],
    )
    sizes = rng.integers(1, 65536, size=n_events)
    offsets = rng.integers(0, 2**20, size=n_events) * 4096

    t0 = 1_700_000_000.0
    deltas = rng.uniform(0.0, 0.05, size=n_events).cumsum()
    ts = t0 + deltas

    labels = np.where(pids == 1002, 1, 0)

    df = pd.DataFrame({
        "Timestamp": ts,
        "Process ID": pids,
        "OpCode": opcodes,
        "Size (Bytes)": sizes,
        "Offset (Bytes)": offsets,
        "Path Name": paths,
        "Label": labels,
    })
    return df


def reference_tokenize_pid(df_pid):
    """Ground-truth loop: per-event tokenize_event with per-PID state."""
    df_sorted = df_pid.sort_values("Timestamp").reset_index(drop=True)
    n = len(df_sorted)
    tokens = np.empty(n * 2, dtype=np.int32)
    sizes = np.empty(n, dtype=np.int32)
    opcodes = np.empty(n, dtype=np.int8)

    last_read_map = {}
    prev_ts = float(df_sorted["Timestamp"].iloc[0])

    for i, row in df_sorted.iterrows():
        ts_sec = float(row["Timestamp"])
        model_op = remap_opcode(int(row["OpCode"]))
        size = int(row["Size (Bytes)"])
        offset = int(row["Offset (Bytes)"])
        path = str(row["Path Name"])

        t1, t2 = tokenize_event(ts_sec, model_op, size, offset,
                                prev_ts, path, last_read_map)
        tokens[2 * i] = t1
        tokens[2 * i + 1] = t2
        sizes[i] = size
        opcodes[i] = model_op
        prev_ts = ts_sec

    return tokens, sizes, opcodes


def test_per_pid_equivalence():
    df = make_fixture()
    print(f"[fixture] {len(df)} events across {df['Process ID'].nunique()} PIDs")

    n_checked_events = 0
    for pid, df_pid in df.groupby("Process ID"):
        batch_tokens, batch_sizes, batch_opcodes = tokenize_parquet_for_pid(df_pid)
        ref_tokens, ref_sizes, ref_opcodes = reference_tokenize_pid(df_pid)

        assert batch_tokens.shape == ref_tokens.shape, \
            f"PID {pid}: token shape mismatch {batch_tokens.shape} vs {ref_tokens.shape}"
        assert np.array_equal(batch_tokens, ref_tokens), \
            f"PID {pid}: tokens differ"
        assert np.array_equal(batch_sizes, ref_sizes), \
            f"PID {pid}: sizes differ"
        assert np.array_equal(batch_opcodes, ref_opcodes), \
            f"PID {pid}: opcodes differ"

        n_checked_events += len(df_pid)
        print(f"  PID {pid}: {len(df_pid):4d} events  tokens OK  sizes OK  opcodes OK")

    assert n_checked_events == len(df)
    print(f"[OK] per-PID equivalence: {n_checked_events} events matched bit-exact")


def test_token_range():
    """Tokens must be 10-bit integers in [0, 1023]."""
    df = make_fixture()
    for pid, df_pid in df.groupby("Process ID"):
        tokens, _sizes, _opcodes = tokenize_parquet_for_pid(df_pid)
        assert tokens.min() >= 0,    f"PID {pid}: token < 0"
        assert tokens.max() <= 1023, f"PID {pid}: token > 1023"
    print("[OK] token range: all tokens in [0, 1023]")


def test_parquet_wrapper():
    """tokenize_parquet should match per-PID calls."""
    df = make_fixture()
    batch_dict = tokenize_parquet(df)

    assert set(batch_dict.keys()) == set(int(p) for p in df["Process ID"].unique())

    for pid, df_pid in df.groupby("Process ID"):
        tok, sz, op, label = batch_dict[int(pid)]
        ref_tok, ref_sz, ref_op = tokenize_parquet_for_pid(df_pid)
        assert np.array_equal(tok, ref_tok), f"PID {pid}: wrapper token mismatch"
        assert np.array_equal(sz, ref_sz),   f"PID {pid}: wrapper sizes mismatch"
        assert np.array_equal(op, ref_op),   f"PID {pid}: wrapper opcodes mismatch"
        assert label == int(df_pid["Label"].iloc[0])
    print("[OK] tokenize_parquet wrapper: per-PID parity")


def test_opcode_remap():
    """Sensor READ=2 must become model READ=0 in the returned opcodes array."""
    df = make_fixture()
    for pid, df_pid in df.groupby("Process ID"):
        _tok, _sz, opcodes = tokenize_parquet_for_pid(df_pid)
        assert 2 not in set(opcodes.tolist()), \
            f"PID {pid}: sensor READ=2 leaked into opcodes"
    print("[OK] opcode remap: sensor READ=2 -> model READ=0")


def test_empty_pid():
    empty_df = pd.DataFrame({
        "Timestamp": [], "Process ID": [], "OpCode": [],
        "Size (Bytes)": [], "Offset (Bytes)": [], "Path Name": [],
    })
    tok, sz, op = tokenize_parquet_for_pid(empty_df)
    assert len(tok) == 0 and len(sz) == 0 and len(op) == 0
    print("[OK] empty PID: returns empty arrays")


def main():
    print("=" * 60)
    print("batch_tokenizer equivalence test")
    print("=" * 60)
    test_per_pid_equivalence()
    test_token_range()
    test_parquet_wrapper()
    test_opcode_remap()
    test_empty_pid()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
