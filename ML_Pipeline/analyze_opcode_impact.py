#!/usr/bin/env python3
"""
analyze_opcode_impact.py
========================
Quantifies the impact of the opcode mislabel on 10-bit tokenization.

eBPF sensor assigns:  vfs_read -> opcode=2, vfs_write -> opcode=1, vfs_rename -> opcode=5
Training code treats:  READ=0, WRITE=1, OPEN=2, CLOSE=3, RENAME=5, DELETE=6

So opcode=2 (actual READ) is interpreted as "OPEN" by training code.
Tokenization clips opcode_q = clip(opcode, 0, 1), making opcode=2 -> 1,
which is the same value as WRITE.  opcode_q=0 (intended for READ=0) never
appears because the sensor never emits opcode=0.

This script samples ~20 parquet files across families and reports:
  1. Opcode value distribution
  2. Verification that opcode_q is always 1
  3. WaR / RaR bit analysis (should be all zeros)
  4. Full 10-bit tokenization with vocab usage stats
  5. Top-20 / bottom-20 tokens
  6. Dead bit analysis
  7. Effective vocab utilization summary
"""

import os
import sys
import glob
import random
import numpy as np
import pandas as pd
from collections import Counter

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                           "dataset_final_for_ai")
SAMPLE_FILES = 20
VOCAB_SIZE = 1024
SEED = 42

# Training-code constants (the "expected" mapping)
READ_OP   = 0   # sensor never emits this
WRITE_OP  = 1
RENAME_OP = 5

random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def discover_parquets(base_dir):
    """Return list of recording.parquet paths, excluding biosnoop and process_tree."""
    pattern = os.path.join(base_dir, "**", "*.parquet")
    all_files = glob.glob(pattern, recursive=True)
    filtered = [f for f in all_files
                if "biosnoop" not in os.path.basename(f).lower()
                and "process_tree" not in os.path.basename(f).lower()]
    return filtered


def family_from_path(path):
    """Extract family name from path (first subdir under dataset_final_for_ai)."""
    rel = os.path.relpath(path, DATASET_DIR)
    parts = rel.replace("\\", "/").split("/")
    return parts[0] if parts else "Unknown"


def tokenize_events(df):
    """
    Replicate the exact 10-bit tokenization from train_ood_clear.py.
    Returns (token1_array, token2_array, intermediates_dict).
    """
    n = len(df)
    ts      = df['Timestamp'].values
    ops     = df['OpCode'].values
    sizes   = df['Size (Bytes)'].values
    offsets = df['Offset (Bytes)'].fillna(0).values

    # Inter-event lapse
    prev_ts = np.empty_like(ts)
    prev_ts[0] = ts[0]
    prev_ts[1:] = ts[:-1]
    lapse = ts - prev_ts
    lapse[0] = 0.0

    # Previous opcode for WaR / RaR
    prev_op = np.empty_like(ops)
    prev_op[0] = ops[0]
    prev_op[1:] = ops[:-1]

    war         = ((prev_op == READ_OP) & (ops == WRITE_OP)).astype(np.int64)
    rar         = ((prev_op == READ_OP) & (ops == READ_OP)).astype(np.int64)
    rename_flag = (ops == RENAME_OP).astype(np.int64)

    delta_t    = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)
    size_q     = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)
    opcode_q   = np.clip(ops.astype(np.int64), 0, 1)
    op_pages   = (offsets / 4096.0).astype(np.int64)
    offset_msb = np.clip((op_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip(op_pages & 0x3, 0, 3).astype(np.int64)
    auxiliary   = (rename_flag << 2 | war << 1 | rar).astype(np.int64) & 0x7

    t1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    t2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    intermediates = {
        'opcode_q': opcode_q,
        'war': war,
        'rar': rar,
        'rename_flag': rename_flag,
        'delta_t': delta_t,
        'size_q': size_q,
        'offset_msb': offset_msb,
        'offset_lsb': offset_lsb,
        'auxiliary': auxiliary,
    }
    return t1, t2, intermediates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("  OPCODE MISLABEL IMPACT ANALYSIS")
    print("  10-bit tokenization audit")
    print("=" * 72)

    # --- Discover and sample files ---
    all_files = discover_parquets(DATASET_DIR)
    print(f"\n[INFO] Found {len(all_files)} parquet files in {DATASET_DIR}")

    # Stratified sampling: pick ~2 per family, fill remainder randomly
    by_family = {}
    for f in all_files:
        fam = family_from_path(f)
        by_family.setdefault(fam, []).append(f)

    sampled = []
    for fam, files in sorted(by_family.items()):
        k = min(2, len(files))
        sampled.extend(random.sample(files, k))

    if len(sampled) < SAMPLE_FILES:
        remaining = [f for f in all_files if f not in sampled]
        extra = min(SAMPLE_FILES - len(sampled), len(remaining))
        sampled.extend(random.sample(remaining, extra))
    elif len(sampled) > SAMPLE_FILES:
        sampled = sampled[:SAMPLE_FILES]

    families_sampled = set(family_from_path(f) for f in sampled)
    print(f"[INFO] Sampled {len(sampled)} files across {len(families_sampled)} families: "
          f"{sorted(families_sampled)}")

    # --- Accumulators ---
    opcode_counter = Counter()
    opcode_q_counter = Counter()
    total_events = 0
    war_total = 0
    rar_total = 0
    rename_total = 0
    all_t1 = []
    all_t2 = []

    # Per-bit accumulators for dead-bit analysis (10 bits each for t1 and t2)
    t1_bit_ones = np.zeros(10, dtype=np.int64)
    t2_bit_ones = np.zeros(10, dtype=np.int64)

    # --- Process sampled files ---
    for i, fpath in enumerate(sampled):
        fam = family_from_path(fpath)
        try:
            df = pd.read_parquet(fpath, engine='pyarrow',
                                 columns=['Timestamp', 'OpCode', 'Size (Bytes)',
                                          'Offset (Bytes)'])
        except Exception as e:
            print(f"  [WARN] Skipping {fpath}: {e}")
            continue

        n = len(df)
        if n == 0:
            continue

        total_events += n

        # 1. Opcode distribution
        for v, cnt in df['OpCode'].value_counts().items():
            opcode_counter[int(v)] += cnt

        # Tokenize
        t1, t2, inter = tokenize_events(df)

        # 2. opcode_q distribution
        for v in np.unique(inter['opcode_q']):
            opcode_q_counter[int(v)] += int(np.sum(inter['opcode_q'] == v))

        # 3. WaR / RaR
        war_total += int(inter['war'].sum())
        rar_total += int(inter['rar'].sum())
        rename_total += int(inter['rename_flag'].sum())

        # Collect tokens
        all_t1.append(t1)
        all_t2.append(t2)

        # Bit-level analysis
        for bit in range(10):
            t1_bit_ones[bit] += int(np.sum((t1 >> bit) & 1))
            t2_bit_ones[bit] += int(np.sum((t2 >> bit) & 1))

        print(f"  [{i+1:2d}/{len(sampled)}] {fam:15s} | {n:>10,} events | {os.path.basename(os.path.dirname(fpath))}")

    # Concatenate all tokens
    all_t1 = np.concatenate(all_t1) if all_t1 else np.array([], dtype=np.int64)
    all_t2 = np.concatenate(all_t2) if all_t2 else np.array([], dtype=np.int64)
    all_tokens = np.concatenate([all_t1, all_t2])

    print(f"\n[INFO] Total events sampled: {total_events:,}")
    print(f"[INFO] Total tokens generated: {len(all_tokens):,} "
          f"({len(all_t1):,} Token1 + {len(all_t2):,} Token2)")

    # ======================================================================
    # 1. Opcode Distribution
    # ======================================================================
    print("\n" + "=" * 72)
    print("  1. RAW OPCODE DISTRIBUTION (sensor values)")
    print("=" * 72)
    print(f"  {'OpCode':>8}  {'Sensor Meaning':>16}  {'Train Meaning':>16}  {'Count':>14}  {'Pct':>7}")
    print("  " + "-" * 68)

    sensor_map = {1: "vfs_write", 2: "vfs_read", 5: "vfs_rename"}
    train_map  = {0: "READ", 1: "WRITE", 2: "OPEN", 3: "CLOSE", 5: "RENAME", 6: "DELETE"}

    for opcode in sorted(opcode_counter.keys()):
        cnt = opcode_counter[opcode]
        pct = 100.0 * cnt / total_events
        sm = sensor_map.get(opcode, "???")
        tm = train_map.get(opcode, "???")
        print(f"  {opcode:>8}  {sm:>16}  {tm:>16}  {cnt:>14,}  {pct:>6.2f}%")

    has_opcode_0 = opcode_counter.get(0, 0) > 0
    print(f"\n  [{'PASS' if not has_opcode_0 else 'FAIL'}] opcode=0 (true READ) events: "
          f"{opcode_counter.get(0, 0):,}")
    print(f"  [INFO] opcode=2 events (READ mislabeled as OPEN): "
          f"{opcode_counter.get(2, 0):,}")

    # ======================================================================
    # 2. opcode_q Verification
    # ======================================================================
    print("\n" + "=" * 72)
    print("  2. opcode_q = clip(opcode, 0, 1) DISTRIBUTION")
    print("=" * 72)
    for v in sorted(opcode_q_counter.keys()):
        cnt = opcode_q_counter[v]
        pct = 100.0 * cnt / total_events
        print(f"  opcode_q={v}: {cnt:>14,} ({pct:.2f}%)")

    all_ones = opcode_q_counter.get(0, 0) == 0
    print(f"\n  [{'PASS' if all_ones else 'FAIL'}] opcode_q is ALWAYS 1 (never 0): {all_ones}")
    if all_ones:
        print("  [INFO] The opcode_q bit carries ZERO discriminative information.")
        print("         Both READ(opcode=2->clip->1) and WRITE(opcode=1->clip->1) map to 1.")

    # ======================================================================
    # 3. WaR and RaR Bits
    # ======================================================================
    print("\n" + "=" * 72)
    print("  3. WaR / RaR / RENAME BIT ANALYSIS")
    print("=" * 72)
    print(f"  WaR events (prev_op==0 & op==1):  {war_total:>14,}  "
          f"({100.0 * war_total / total_events:.4f}%)")
    print(f"  RaR events (prev_op==0 & op==0):  {rar_total:>14,}  "
          f"({100.0 * rar_total / total_events:.4f}%)")
    print(f"  RENAME events (op==5):             {rename_total:>14,}  "
          f"({100.0 * rename_total / total_events:.4f}%)")

    war_dead = war_total == 0
    rar_dead = rar_total == 0
    print(f"\n  [{'PASS' if war_dead else 'FAIL'}] WaR is always 0: {war_dead}")
    print(f"  [{'PASS' if rar_dead else 'FAIL'}] RaR is always 0: {rar_dead}")
    if war_dead and rar_dead:
        print("  [INFO] Since sensor never emits opcode=0, WaR and RaR are permanently dead.")
        print("         Only the RENAME bit (bit2 of aux) can ever be 1.")

    # ======================================================================
    # 4. Full Tokenization & Vocab Usage
    # ======================================================================
    print("\n" + "=" * 72)
    print("  4. TOKEN VOCABULARY USAGE")
    print("=" * 72)

    token_counts = Counter(all_tokens.tolist())
    unique_tokens = len(token_counts)
    dead_tokens = VOCAB_SIZE - unique_tokens
    dead_pct = 100.0 * dead_tokens / VOCAB_SIZE

    # Separate Token1 (0-511) and Token2 (512-1023) ranges
    t1_unique = set(all_t1.tolist())
    t2_unique = set(all_t2.tolist())

    print(f"  Total unique token IDs used: {unique_tokens} / {VOCAB_SIZE}")
    print(f"    Token1 range [0-511]:   {len(t1_unique)} unique")
    print(f"    Token2 range [512-1023]: {len(t2_unique)} unique")
    print(f"  Dead vocab slots: {dead_tokens} ({dead_pct:.1f}%)")

    # ======================================================================
    # 5. Top-20 and Bottom-20 Tokens
    # ======================================================================
    print("\n" + "=" * 72)
    print("  5. TOP-20 MOST FREQUENT TOKENS")
    print("=" * 72)
    print(f"  {'Rank':>4}  {'TokenID':>8}  {'Type':>6}  {'Count':>14}  {'Pct':>7}  Decoded")
    print("  " + "-" * 72)

    for rank, (tid, cnt) in enumerate(token_counts.most_common(20), 1):
        pct = 100.0 * cnt / len(all_tokens)
        ttype = "Token1" if tid < 512 else "Token2"
        decoded = decode_token(tid)
        print(f"  {rank:>4}  {tid:>8}  {ttype:>6}  {cnt:>14,}  {pct:>6.2f}%  {decoded}")

    print(f"\n  BOTTOM-20 (least frequent, non-zero)")
    print(f"  {'Rank':>4}  {'TokenID':>8}  {'Type':>6}  {'Count':>14}  {'Pct':>7}  Decoded")
    print("  " + "-" * 72)
    bottom = token_counts.most_common()[-20:]
    for rank, (tid, cnt) in enumerate(reversed(bottom), 1):
        pct = 100.0 * cnt / len(all_tokens)
        ttype = "Token1" if tid < 512 else "Token2"
        decoded = decode_token(tid)
        print(f"  {rank:>4}  {tid:>8}  {ttype:>6}  {cnt:>14,}  {pct:>6.2f}%  {decoded}")

    # ======================================================================
    # 6. Dead Bit Analysis
    # ======================================================================
    print("\n" + "=" * 72)
    print("  6. BIT-LEVEL ANALYSIS (which bits are dead?)")
    print("=" * 72)

    n_t1 = len(all_t1)
    n_t2 = len(all_t2)

    t1_bit_labels = [
        "bit0: opcode_q",
        "bit1: size_q[0]",
        "bit2: size_q[1]",
        "bit3: size_q[2]",
        "bit4: size_q[3]",
        "bit5: delta_t[0]",
        "bit6: delta_t[1]",
        "bit7: delta_t[2]",
        "bit8: delta_t[3]",
        "bit9: type=0 (always 0)",
    ]

    t2_bit_labels = [
        "bit0: RaR",
        "bit1: WaR",
        "bit2: RENAME",
        "bit3: offset_lsb[0]",
        "bit4: offset_lsb[1]",
        "bit5: offset_msb[0]",
        "bit6: offset_msb[1]",
        "bit7: offset_msb[2]",
        "bit8: offset_msb[3]",
        "bit9: type=1 (always 1)",
    ]

    print("\n  Token1 bits (IO_CMD: [0 | delta_t(4) | size_q(4) | opcode_q(1)]):")
    dead_bits_t1 = []
    for bit in range(10):
        ones = t1_bit_ones[bit]
        zeros = n_t1 - ones
        pct_one = 100.0 * ones / n_t1 if n_t1 > 0 else 0
        is_dead = (ones == 0 or ones == n_t1)
        status = "[DEAD]" if is_dead else "[LIVE]"
        val_str = f"always={'1' if ones == n_t1 else '0'}" if is_dead else f"{pct_one:.1f}% ones"
        print(f"    {status} {t1_bit_labels[bit]:30s}  {val_str}")
        if is_dead:
            dead_bits_t1.append(t1_bit_labels[bit])

    print("\n  Token2 bits (IO_CTX: [1 | offset_msb(4) | offset_lsb(2) | aux(3)]):")
    dead_bits_t2 = []
    for bit in range(10):
        ones = t2_bit_ones[bit]
        zeros = n_t2 - ones
        pct_one = 100.0 * ones / n_t2 if n_t2 > 0 else 0
        is_dead = (ones == 0 or ones == n_t2)
        status = "[DEAD]" if is_dead else "[LIVE]"
        val_str = f"always={'1' if ones == n_t2 else '0'}" if is_dead else f"{pct_one:.1f}% ones"
        print(f"    {status} {t2_bit_labels[bit]:30s}  {val_str}")
        if is_dead:
            dead_bits_t2.append(t2_bit_labels[bit])

    # ======================================================================
    # 7. Summary
    # ======================================================================
    print("\n" + "=" * 72)
    print("  7. SUMMARY")
    print("=" * 72)

    total_dead_bits = len(dead_bits_t1) + len(dead_bits_t2)
    # Subtract the type bits (bit9) which are dead by design
    mislabel_dead_bits = total_dead_bits - 2  # bit9 in both t1 and t2 are by-design

    print(f"\n  {unique_tokens} out of {VOCAB_SIZE} tokens are used. "
          f"{dead_pct:.1f}% of vocab is dead.")
    print(f"\n  Dead bits due to opcode mislabel: {mislabel_dead_bits}")
    if dead_bits_t1:
        print(f"    Token1 dead bits: {[b for b in dead_bits_t1 if 'type' not in b]}")
    if dead_bits_t2:
        print(f"    Token2 dead bits: {[b for b in dead_bits_t2 if 'type' not in b]}")

    print(f"\n  Effective information per I/O event:")
    live_t1 = 10 - len(dead_bits_t1)
    live_t2 = 10 - len(dead_bits_t2)
    print(f"    Token1: {live_t1} live bits out of 10  "
          f"(delta_t=4b, size_q=4b, {'opcode_q=DEAD' if 'opcode_q' in str(dead_bits_t1) else 'opcode_q=1b'})")
    print(f"    Token2: {live_t2} live bits out of 10  "
          f"(offset=6b, RENAME={'LIVE' if rename_total > 0 else 'DEAD'}, "
          f"WaR={'DEAD' if war_dead else 'LIVE'}, RaR={'DEAD' if rar_dead else 'LIVE'})")
    print(f"    Total live bits per event: {live_t1 + live_t2} out of 20")

    print("\n  Root cause: eBPF sensor emits opcode=2 for READ, but training code")
    print("  defines READ_OP=0. Since opcode=0 never appears in data:")
    print("    - opcode_q = clip(opcode, 0, 1) is always 1 (1 dead bit)")
    print("    - WaR = (prev_op==0) & (op==1) is always False (1 dead bit)")
    print("    - RaR = (prev_op==0) & (op==0) is always False (1 dead bit)")
    print(f"    - 3 bits wasted -> reduces effective vocab by ~{2**3}x")

    print("\n" + "=" * 72)
    print("  [DONE] Analysis complete.")
    print("=" * 72)


def decode_token(tid):
    """Human-readable decode of a 10-bit token ID."""
    if tid < 512:
        # Token1: [0 | delta_t(4) | size_q(4) | opcode_q(1)]
        opcode_q = tid & 0x1
        size_q   = (tid >> 1) & 0xF
        delta_t  = (tid >> 5) & 0xF
        return f"T1: dt={delta_t} sz={size_q} op={opcode_q}"
    else:
        # Token2: [1 | offset_msb(4) | offset_lsb(2) | aux(3)]
        aux        = tid & 0x7
        offset_lsb = (tid >> 3) & 0x3
        offset_msb = (tid >> 5) & 0xF
        rar    = (aux >> 0) & 1
        war    = (aux >> 1) & 1
        rename = (aux >> 2) & 1
        return (f"T2: off_msb={offset_msb} off_lsb={offset_lsb} "
                f"REN={rename} WaR={war} RaR={rar}")


if __name__ == "__main__":
    main()
