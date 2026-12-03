# war_rar_clear.py
# CLEAR-inspired WaR/RaR computation with consume-on-write + merge-on-read.
#
# Reference: CLEAR paper (Bringoltz et al., NeurIPS 2025) §2.1 + §4.
#
# Adaptation summary (deviations from CLEAR are deliberate, see thesis Ch3):
#   1. Scope: per-(PID, path) instead of global NVMe LBA — required because
#      VFS file offsets are per-file, not disk-global.
#   2. Data structure: sorted-interval list with bisect, in place of CLEAR's
#      cuckoo-hash + chunked segments.  Justified for our scope by smoke
#      test (422K events/s on synthetic 100K-event workload, single path).
#      No formal proof of "smaller scope → smaller history" — must measure.
#   3. Output: 0/1 bit per event, not CLEAR's (length, lapse) pair.
#      Sufficient for our 3-bit aux token slot.
#
# Semantics implemented (matching CLEAR's two-instance read/write managers):
#   * WRITE event:  scan stored READ intervals on same path; if any overlap
#                   set WaR=1.  Then CONSUME — split/remove the overlapping
#                   portions of stored reads (so future writes do not see
#                   already-consumed regions).  Matches CLEAR
#                   check_intersection_in_chunk(is_read=False).
#   * READ event:   scan stored READ intervals on same path; if any overlap
#                   set RaR=1.  Then INSERT new interval into the sorted
#                   list, MERGING overlapping/adjacent intervals to
#                   maintain the invariant that stored intervals are sorted
#                   and pairwise non-overlapping.  Matches CLEAR's read-side
#                   bite/merge behaviour.
#
# Invariant (asserted in tests, not formally proved):
#   For every path, read_hist[path] is sorted by start AND pairwise
#   non-overlapping.  Both _overlap_and_consume and _insert_merge preserve
#   this invariant.
#
# Performance: O(log n) bisect per query + O(matches) for split/merge work.
# Hypothesis (NOT yet measured): per-(PID, path) histories stay small after
# consume + merge, so amortised cost per event is small constant.  To
# verify, log max(len(read_hist[path])) during real-data run.
#
# What we deliberately did NOT implement:
#   * RAW (read-after-write) and WAW (write-after-write) features —
#     scope decision 2026-05-02, only WaR + RaR needed for current A/B test.
#   * CLEAR's length-of-overlap and time-lapse outputs — only 0/1 bit needed.
#   * LBA quantisation (CLEAR's slba // 512) — we work at byte level.

from __future__ import annotations

import bisect
from typing import Dict, List, Tuple

import numpy as np


def _overlap_and_consume(intervals: List[Tuple[int, int]],
                         w_off: int, w_end: int) -> bool:
    """Mark overlap, remove/split overlapping portions of intervals.

    Pre-condition: intervals is sorted by start AND pairwise non-overlapping.
    Post-condition: same invariant holds.
    Returns True iff any overlap with [w_off, w_end) was found.
    """
    if not intervals:
        return False

    # Cutoff: first index where interval start >= w_end. All earlier
    # intervals have start < w_end (potential overlap candidates).
    cutoff = bisect.bisect_left(intervals, (w_end,))
    if cutoff == 0:
        return False

    overlap_found = False
    survivors: List[Tuple[int, int]] = []
    for j in range(cutoff):
        s, e = intervals[j]
        if e <= w_off:
            # No overlap (ends before write starts) — keep as-is.
            survivors.append((s, e))
            continue
        # Overlap exists: [s, e) intersects [w_off, w_end).
        overlap_found = True
        if s < w_off:
            survivors.append((s, w_off))   # left non-overlap survives
        if e > w_end:
            survivors.append((w_end, e))   # right non-overlap survives
        # The overlapping portion is consumed (dropped).

    # Replace candidate range; non-candidates [cutoff:] untouched.
    # Because input was non-overlapping, survivors are non-overlapping
    # and emitted in start order (we iterate left-to-right, append
    # left-piece before right-piece per candidate).
    intervals[:cutoff] = survivors
    return overlap_found


# Hard cap on per-path read history.  Matches CLEAR's `balance_size()` design
# (`max_num_of_segments=50000` in the paper).  When exceeded we drop the oldest
# half; this is a CLEAR-style FIFO bound, not a CLEAR-faithful simulation —
# document in thesis as approximation.
_MAX_HIST_PER_PATH = 4096


def _insert_merge(intervals: List[Tuple[int, int]],
                  new_off: int, new_end: int) -> bool:
    """Insert [new_off, new_end), merging with overlapping/adjacent stored
    intervals.  Maintains sorted + non-overlapping invariant.

    Returns True iff the new interval overlaps any stored interval (RaR=1).
    Adjacency (touching, end == new_off) does NOT count as overlap for the
    bit, but is merged structurally.

    Performance: O(log n) bisect on END values (the invariant of sorted +
    non-overlapping implies ends are also monotonic non-decreasing) + O(k)
    where k = number of intervals merged (typically 0 or 1).  Slice
    replacement at the end is O(n) in the worst case but k stays small in
    practice, so insertion cost is dominated by bisect.
    """
    n = len(intervals)
    if n == 0:
        intervals.append((new_off, new_end))
        return False

    # Invariant: intervals[i].end <= intervals[i+1].start (non-overlapping),
    # so ends are monotonic non-decreasing.  Hybrid search: linear scan
    # beats bisect+lambda on small lists due to function-call overhead;
    # bisect wins on long lists.  Threshold 32 chosen empirically to give
    # both tight Akira (mostly small lists) and pathological (long lists)
    # workloads good performance.
    if n < 32:
        low = 0
        while low < n and intervals[low][1] < new_off:
            low += 1
    else:
        low = bisect.bisect_left(intervals, new_off, key=lambda iv: iv[1])

    if low == n or intervals[low][0] > new_end:
        # No overlap and no adjacency-merge — pure insert at low.
        intervals.insert(low, (new_off, new_end))
        if n + 1 > _MAX_HIST_PER_PATH:
            del intervals[: (n + 1) // 2]   # FIFO drop oldest half
        return False

    # Find last interval that touches/overlaps [new_off, new_end].  Starts
    # are also sorted; same hybrid trick.
    if n - low < 32:
        high = low
        while high < n and intervals[high][0] <= new_end:
            high += 1
    else:
        high = bisect.bisect_right(intervals, new_end, key=lambda iv: iv[0])

    # Determine RaR: strict overlap (not just adjacency) anywhere in [low, high)
    rar = False
    for j in range(low, high):
        s, e = intervals[j]
        if e > new_off and s < new_end:
            rar = True
            break

    merged_off = min(new_off, intervals[low][0])
    merged_end = max(new_end, intervals[high - 1][1])
    intervals[low:high] = [(merged_off, merged_end)]
    if len(intervals) > _MAX_HIST_PER_PATH:
        del intervals[: len(intervals) // 2]
    return rar


def compute_war_rar_batch_clear(opcodes, paths, offsets, sizes,
                                read_opcode: int = 0,
                                write_opcode: int = 1):
    """Batch CLEAR-inspired WaR/RaR for a single process.

    See module docstring for semantics + deliberate deviations from CLEAR.

    Args:
        opcodes:      1-D array of opcodes (length n).
        paths:        1-D array of file-path strings (length n).
        offsets:      1-D array of byte offsets.
        sizes:        1-D array of byte sizes.
        read_opcode:  value representing READ (0=model, 2=sensor).
        write_opcode: value representing WRITE (default 1).

    Returns:
        (war, rar) — int64 arrays of length n.
    """
    n = len(opcodes)
    war = np.zeros(n, dtype=np.int64)
    rar = np.zeros(n, dtype=np.int64)
    read_hist: Dict[str, List[Tuple[int, int]]] = {}

    for i in range(n):
        op = int(opcodes[i])
        path = paths[i]
        off = int(offsets[i])
        end = off + int(sizes[i])

        if op == write_opcode:
            hist = read_hist.get(path)
            if hist and _overlap_and_consume(hist, off, end):
                war[i] = 1
                if not hist:
                    del read_hist[path]
        elif op == read_opcode:
            hist = read_hist.setdefault(path, [])
            if _insert_merge(hist, off, end):
                rar[i] = 1

    return war, rar


def compute_war_rar_event_clear(model_opcode, path, offset, size,
                                read_hist_map):
    """Single-event variant for real-time inference.

    Mutates read_hist_map (dict[path] -> sorted non-overlapping intervals).
    Same semantics as the batch version.

    Returns:
        (war_bit, rar_bit) — ints, 0 or 1.
    """
    war = 0
    rar = 0
    end = offset + size

    if model_opcode == 1:  # WRITE
        hist = read_hist_map.get(path)
        if hist and _overlap_and_consume(hist, offset, end):
            war = 1
            if not hist:
                del read_hist_map[path]
    elif model_opcode == 0:  # READ
        hist = read_hist_map.setdefault(path, [])
        if _insert_merge(hist, offset, end):
            rar = 1

    return war, rar
