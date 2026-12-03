# tokenizer.py
# Incremental per-event tokenizer for TRACE real-time inference.
# Produces identical tokens as the batch preprocess_and_tokenize() in
# thesis/kaggle_eval_all_families.py lines 53-90.
#
# Each I/O event -> 2 tokens (10-bit each, VOCAB=1024):
#   Token1: [0 | delta_t(4b) | size_q(4b) | opcode_q(1b)]
#   Token2: [1 | offset_msb(4b) | offset_lsb(2b) | aux(3b)]
#            aux: bit2=RENAME, bit1=WaR, bit0=RaR
#
# WaR/RaR use CLEAR-style byte-overlap (same-file, offset+size overlap).

import math

from war_rar import compute_war_rar_event


def remap_opcode(sensor_opcode):
    """Remap sensor opcode to model opcode.

    Sensor: READ=2, WRITE=1, RENAME=5
    Model:  READ=0, WRITE=1, RENAME=5
    """
    if sensor_opcode == 2:
        return 0
    return sensor_opcode


def tokenize_event(ts_sec, model_opcode, size, offset,
                   prev_ts_sec, path, last_read_map):
    """Tokenize a single I/O event into (token1, token2).

    Args:
        ts_sec:        Timestamp in seconds (float).
        model_opcode:  Opcode AFTER remap (READ=0, WRITE=1, RENAME=5).
        size:          I/O size in bytes.
        offset:        File offset in bytes.
        prev_ts_sec:   Previous event timestamp (seconds). Use ts_sec for first event.
        path:          File path string for byte-overlap WaR/RaR.
        last_read_map: Mutable dict tracking latest READ per file (from PIDState).

    Returns:
        (token1, token2) as ints in [0, 1023].
    """
    # delta_t: log2(milliseconds + 1), clamped [0, 15]
    lapse = ts_sec - prev_ts_sec
    if lapse < 0:
        lapse = 0.0
    delta_t = min(int(math.log2(lapse * 1000.0 + 1.0)), 15)

    # size: log2(bytes + 1), clamped [0, 15]
    size_q = min(int(math.log2(float(size) + 1.0)), 15)

    # opcode: clip to 1 bit (READ=0, WRITE=1; RENAME=5 clips to 1)
    opcode_q = min(model_opcode, 1)

    # offset: convert to 4096-byte page units, split MSB(4) + LSB(2)
    offset_pages = int(offset / 4096)
    offset_msb = (offset_pages >> 2) & 0xF
    offset_lsb = offset_pages & 0x3

    # aux bits: RENAME=bit2, WaR=bit1, RaR=bit0
    rename_flag = 1 if model_opcode == 5 else 0
    war, rar = compute_war_rar_event(model_opcode, path, offset, size,
                                     last_read_map)
    auxiliary = ((rename_flag << 2) | (war << 1) | rar) & 0x7

    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    return (token1, token2)
