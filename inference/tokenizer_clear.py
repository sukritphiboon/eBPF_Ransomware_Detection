# tokenizer_clear.py
# Per-event tokenizer with CLEAR-faithful WaR/RaR semantics.
#
# Identical to tokenizer.py except imports compute_war_rar_event_clear,
# which keeps ALL READ intervals per path (CLEAR §2.1+§4) instead of only
# the latest read.  Token bit layout is unchanged — only the WaR/RaR bits
# may differ from tokenizer.py for the same input event sequence.

import math

from war_rar_clear import compute_war_rar_event_clear


def remap_opcode(sensor_opcode):
    """Remap sensor opcode to model opcode.

    Sensor: READ=2, WRITE=1, RENAME=5
    Model:  READ=0, WRITE=1, RENAME=5
    """
    if sensor_opcode == 2:
        return 0
    return sensor_opcode


def tokenize_event_clear(ts_sec, model_opcode, size, offset,
                         prev_ts_sec, path, read_hist_map):
    """Tokenize a single I/O event with CLEAR-faithful WaR/RaR.

    Args:
        ts_sec:        Timestamp in seconds (float).
        model_opcode:  Opcode AFTER remap (READ=0, WRITE=1, RENAME=5).
        size:          I/O size in bytes.
        offset:        File offset in bytes.
        prev_ts_sec:   Previous event timestamp (seconds). Use ts_sec for first.
        path:          File path string.
        read_hist_map: Mutable dict[path] -> list[(start, end)] tracking ALL
                       READ intervals per file (CLEAR-faithful).

    Returns:
        (token1, token2) as ints in [0, 1023].
    """
    lapse = ts_sec - prev_ts_sec
    if lapse < 0:
        lapse = 0.0
    delta_t = min(int(math.log2(lapse * 1000.0 + 1.0)), 15)

    size_q = min(int(math.log2(float(size) + 1.0)), 15)
    opcode_q = min(model_opcode, 1)

    offset_pages = int(offset / 4096)
    offset_msb = (offset_pages >> 2) & 0xF
    offset_lsb = offset_pages & 0x3

    rename_flag = 1 if model_opcode == 5 else 0
    war, rar = compute_war_rar_event_clear(model_opcode, path, offset, size,
                                           read_hist_map)
    auxiliary = ((rename_flag << 2) | (war << 1) | rar) & 0x7

    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    return (token1, token2)
