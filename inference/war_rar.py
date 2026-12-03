# war_rar.py
# CLEAR-style byte-overlap WaR/RaR computation.
#
# CLEAR paper (Bringoltz et al., NeurIPS 2025) defines WaR as:
#   For each WRITE command c, find the latest READ c' whose byte range
#   [offset, offset+size] overlaps with c's byte range.  WaR=1 if overlap>0.
#
# Our VFS-level adaptation: also requires same file path, since VFS offsets
# are per-file (unlike NVMe disk-level offsets in CLEAR).

import numpy as np


def compute_war_rar_batch(opcodes, paths, offsets, sizes,
                          read_opcode=0, write_opcode=1):
    """Batch CLEAR-style byte-overlap WaR/RaR for a single process.

    Tracks the latest READ per file path.  For each subsequent WRITE (or READ)
    on the same file, checks whether byte ranges overlap.

    Args:
        opcodes:      1-D array of opcodes.
        paths:        1-D array of file-path strings (same length).
        offsets:      1-D array of byte offsets (int/float).
        sizes:        1-D array of byte sizes   (int/float).
        read_opcode:  value representing READ  in *opcodes* (0=model, 2=sensor).
        write_opcode: value representing WRITE in *opcodes* (default 1).

    Returns:
        (war, rar) — two int64 arrays, same length as *opcodes*.
    """
    n = len(opcodes)
    war = np.zeros(n, dtype=np.int64)
    rar = np.zeros(n, dtype=np.int64)
    last_read = {}  # path -> (start, end)

    for i in range(n):
        op   = int(opcodes[i])
        path = paths[i]
        off  = int(offsets[i])
        end  = off + int(sizes[i])

        if op == write_opcode:
            if path in last_read:
                r_off, r_end = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    war[i] = 1
        elif op == read_opcode:
            if path in last_read:
                r_off, r_end = last_read[path]
                if min(end, r_end) > max(off, r_off):
                    rar[i] = 1
            last_read[path] = (off, end)

    return war, rar


def compute_war_rar_event(model_opcode, path, offset, size, last_read_map):
    """Single-event CLEAR-style byte-overlap check for real-time inference.

    Mutates *last_read_map* (dict[path] -> (start, end)).

    Args:
        model_opcode:  opcode after remap (READ=0, WRITE=1, RENAME=5).
        path:          file path string.
        offset:        byte offset (int).
        size:          byte size   (int).
        last_read_map: mutable dict tracking latest READ per file path.

    Returns:
        (war_bit, rar_bit) — ints, 0 or 1.
    """
    war = 0
    rar = 0
    end = offset + size

    if model_opcode == 1:  # WRITE
        if path in last_read_map:
            r_off, r_end = last_read_map[path]
            if min(end, r_end) > max(offset, r_off):
                war = 1
    elif model_opcode == 0:  # READ
        if path in last_read_map:
            r_off, r_end = last_read_map[path]
            if min(end, r_end) > max(offset, r_off):
                rar = 1
        last_read_map[path] = (offset, end)

    return war, rar
