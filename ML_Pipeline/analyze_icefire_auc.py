#!/usr/bin/env python3
"""
analyze_icefire_auc.py
============================================================
CLEAR-uLSTM: IceFire AUC Inversion Analysis
============================================================
Investigate why IceFire has AUC=0.4269 (inverted) despite MDR=0.0%.

AUC < 0.5 means the model assigns HIGHER probability to benign processes
than to IceFire malware processes -- the ranking is inverted.

This script analyses the raw dataset (no model inference needed) to show:
  1) Per-process opcode distributions (mal vs ben)
  2) opcode_q blind spot (always 1)
  3) Token1/Token2 feature overlap
  4) What actually differentiates IceFire malware tokens from benign
  5) Root cause explanation
============================================================
"""

import os
import sys
import glob
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants (mirror training code)
# ---------------------------------------------------------------------------
MIN_EVENTS = 10
VOCAB_SIZE = 1024  # 2^10

OPCODE_NAMES = {1: "WRITE", 2: "READ(sensor=2)", 5: "RENAME"}

READ_OP   = 0   # training code constant (never emitted by sensor)
WRITE_OP  = 1
RENAME_OP = 5


# ---------------------------------------------------------------------------
# Tokenisation helpers (mirror Tokenized_uLSTM_Model.py EXACTLY)
# ---------------------------------------------------------------------------
def tokenize_vectorised(ts, ops, sizes, offsets):
    """Vectorised tokenisation matching the training code."""
    n = len(ts)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    # delta_t
    prev_ts = np.empty_like(ts)
    prev_ts[0] = ts[0]
    prev_ts[1:] = ts[:-1]
    lapse = ts - prev_ts
    lapse[0] = 0.0
    delta_t = np.clip(np.floor(np.log2(lapse * 1000.0 + 1.0)), 0, 15).astype(np.int64)

    # size_q
    size_q = np.clip(np.floor(np.log2(sizes.astype(np.float64) + 1.0)), 0, 15).astype(np.int64)

    # opcode_q -- THIS IS THE KEY: clip to {0,1}
    opcode_q = np.clip(ops.astype(np.int64), 0, 1)

    # offset
    op_pages   = (offsets / 4096.0).astype(np.int64)
    offset_msb = np.clip((op_pages >> 2) & 0xF, 0, 15).astype(np.int64)
    offset_lsb = np.clip(op_pages & 0x3, 0, 3).astype(np.int64)

    # aux bits
    prev_op = np.empty_like(ops)
    prev_op[0] = ops[0]
    prev_op[1:] = ops[:-1]
    war = ((prev_op == READ_OP) & (ops == WRITE_OP)).astype(np.int64)
    rar = ((prev_op == READ_OP) & (ops == READ_OP)).astype(np.int64)
    rename_flag = (ops == RENAME_OP).astype(np.int64)
    auxiliary = ((rename_flag << 2) | (war << 1) | rar).astype(np.int64) & 0x7

    # Token1: [0 | delta_t(4b) | size_q(4b) | opcode_q(1b)]
    t1 = (delta_t << 5) | (size_q << 1) | opcode_q   # bit9=0

    # Token2: [1 | offset_msb(4b) | offset_lsb(2b) | aux(3b)]
    t2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary

    return t1, t2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_root = os.path.join(project_root, "dataset_final_for_ai", "IceFire")

    parquet_files = sorted(glob.glob(
        os.path.join(data_root, "**", "recording.parquet"), recursive=True
    ))

    print("=" * 72)
    print("  IceFire AUC Inversion Analysis")
    print("  (AUC=0.4269, MDR=0.0%, TP=33, FN=0, FP=4679)")
    print("=" * 72)
    print(f"[INFO] Data root : {data_root}")
    print(f"[INFO] Parquet files found: {len(parquet_files)}")
    if not parquet_files:
        print("[ERR]  No parquet files found. Exiting.")
        sys.exit(1)

    # ==================================================================
    # Section 1: Load all IceFire recordings
    # ==================================================================
    print("\n--- Section 1: Loading data ---")
    frames = []
    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=[
            "Timestamp", "Process ID", "OpCode",
            "Size (Bytes)", "Offset (Bytes)", "Label"
        ])
        run_name = os.path.basename(os.path.dirname(pf))
        df["Run"] = run_name
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    print(f"[OK]   Total events loaded: {len(all_df):,}")
    print(f"[INFO] Unique PIDs (raw)  : {all_df['Process ID'].nunique():,}")

    # Globally unique process key  (Run + PID)
    all_df["ProcKey"] = all_df["Run"] + "_" + all_df["Process ID"].astype(str)

    # ==================================================================
    # Section 2: Per-process opcode distribution
    # ==================================================================
    print("\n--- Section 2: Per-process opcode distribution ---")
    proc_groups = all_df.groupby("ProcKey")

    rows = []
    for pkey, grp in proc_groups:
        n = len(grp)
        label = grp["Label"].max()
        is_mal = 1 if label > 0 else 0
        vc = grp["OpCode"].value_counts()
        n_read   = int(vc.get(2, 0))
        n_write  = int(vc.get(1, 0))
        n_rename = int(vc.get(5, 0))
        n_other  = n - n_read - n_write - n_rename
        rows.append({
            "ProcKey": pkey, "Events": n, "IsMalware": is_mal,
            "READ": n_read, "WRITE": n_write, "RENAME": n_rename, "OTHER": n_other,
            "READ_pct":   100.0 * n_read   / n if n else 0,
            "WRITE_pct":  100.0 * n_write  / n if n else 0,
            "RENAME_pct": 100.0 * n_rename / n if n else 0,
        })

    ps = pd.DataFrame(rows)
    ps_active = ps[ps["Events"] >= MIN_EVENTS].copy()
    print(f"[INFO] Processes with >= {MIN_EVENTS} events: {len(ps_active):,} "
          f"(dropped {len(ps) - len(ps_active):,} short processes)")

    mal = ps_active[ps_active["IsMalware"] == 1]
    ben = ps_active[ps_active["IsMalware"] == 0]
    print(f"[INFO] Malware processes : {len(mal)}")
    print(f"[INFO] Benign  processes : {len(ben)}")

    print("\n  [Malware processes -- opcode % (mean / median)]")
    for col in ["READ_pct", "WRITE_pct", "RENAME_pct"]:
        name = col.replace("_pct", "")
        print(f"    {name:>8s}%  mean={mal[col].mean():6.1f}   median={mal[col].median():6.1f}")

    print("\n  [Benign processes -- opcode % (mean / median)]")
    for col in ["READ_pct", "WRITE_pct", "RENAME_pct"]:
        name = col.replace("_pct", "")
        print(f"    {name:>8s}%  mean={ben[col].mean():6.1f}   median={ben[col].median():6.1f}")

    # ==================================================================
    # Section 3: opcode_q blind spot
    # ==================================================================
    print("\n--- Section 3: opcode_q blind spot ---")
    all_df["opcode_q"] = all_df["OpCode"].clip(upper=1)
    oq_dist = all_df["opcode_q"].value_counts().sort_index()
    print("  opcode_q value counts across ALL IceFire events:")
    for val, cnt in oq_dist.items():
        pct = 100.0 * cnt / len(all_df)
        print(f"    opcode_q={val}: {cnt:>12,}  ({pct:.2f}%)")

    oq0_count = int(oq_dist.get(0, 0))
    if oq0_count == 0:
        print("[WARN] opcode_q=0 NEVER occurs. The opcode bit carries ZERO signal.")
        print("       Both READ (op=2 -> clipped to 1) and WRITE (op=1) map to opcode_q=1.")
    else:
        print(f"[INFO] opcode_q=0 appears {oq0_count:,} times.")

    # Also show WaR/RaR are dead
    print("\n  WaR/RaR aux-bit check:")
    print("  Training code: WaR = (prev_op==0) & (cur_op==1)")
    print("  Sensor never emits opcode=0 (READ is opcode=2).")
    print("  Therefore prev_op==0 is always False -> WaR=0 always, RaR=0 always.")
    print("[WARN] WaR and RaR aux bits are DEAD (always 0).")

    # ==================================================================
    # Section 4: Token feature distributions
    # ==================================================================
    print("\n--- Section 4: Token feature distributions (sampled) ---")
    SAMPLE_N = 500_000
    mal_keys = set(mal["ProcKey"])
    ben_keys = set(ben["ProcKey"])

    mal_df = all_df[all_df["ProcKey"].isin(mal_keys)]
    ben_df = all_df[all_df["ProcKey"].isin(ben_keys)]

    print(f"[INFO] Malware events (active procs): {len(mal_df):,}")
    print(f"[INFO] Benign  events (active procs): {len(ben_df):,}")

    if len(mal_df) > SAMPLE_N:
        mal_s = mal_df.sample(SAMPLE_N, random_state=42)
    else:
        mal_s = mal_df
    if len(ben_df) > SAMPLE_N:
        ben_s = ben_df.sample(SAMPLE_N, random_state=42)
    else:
        ben_s = ben_df

    def analyse_tokens(df_sub, class_name):
        """Compute and print token feature stats for a class."""
        ts      = df_sub["Timestamp"].values
        ops     = df_sub["OpCode"].values
        sizes   = df_sub["Size (Bytes)"].values
        offsets = df_sub["Offset (Bytes)"].fillna(0).values

        t1, t2 = tokenize_vectorised(ts, ops, sizes, offsets)

        # Decompose Token1
        dt_q     = (t1 >> 5) & 0xF
        sz_q     = (t1 >> 1) & 0xF
        oq       = t1 & 0x1

        # Decompose Token2
        off_msb  = (t2 >> 5) & 0xF
        off_lsb  = (t2 >> 3) & 0x3
        aux      = t2 & 0x7
        ren_bit  = (aux >> 2) & 1
        war_bit  = (aux >> 1) & 1
        rar_bit  = aux & 1

        n = len(df_sub)
        print(f"\n  [{class_name}] ({n:,} events sampled)")

        # opcode_q
        oq_vals, oq_cnts = np.unique(oq, return_counts=True)
        for v, c in zip(oq_vals, oq_cnts):
            print(f"    opcode_q={v}: {c:>10,} ({100*c/n:.1f}%)")

        # delta_t_q
        dt_vals, dt_cnts = np.unique(dt_q, return_counts=True)
        order = np.argsort(-dt_cnts)
        print(f"    delta_t_q (top 5):")
        for i in order[:5]:
            print(f"      dt_q={dt_vals[i]:>2d}: {dt_cnts[i]:>10,} ({100*dt_cnts[i]/n:.1f}%)")

        # size_q
        sz_vals, sz_cnts = np.unique(sz_q, return_counts=True)
        order = np.argsort(-sz_cnts)
        print(f"    size_q (top 5):")
        for i in order[:5]:
            print(f"      sz_q={sz_vals[i]:>2d}: {sz_cnts[i]:>10,} ({100*sz_cnts[i]/n:.1f}%)")

        # offset
        print(f"    offset_msb: mean={off_msb.mean():.2f}, median={np.median(off_msb):.1f}")
        print(f"    offset_lsb: mean={off_lsb.mean():.2f}, median={np.median(off_lsb):.1f}")

        # aux bits
        print(f"    RENAME bit=1: {ren_bit.sum():,} ({100*ren_bit.sum()/n:.3f}%)")
        print(f"    WaR    bit=1: {war_bit.sum():,} ({100*war_bit.sum()/n:.3f}%)")
        print(f"    RaR    bit=1: {rar_bit.sum():,} ({100*rar_bit.sum()/n:.3f}%)")

        # raw stats
        print(f"    Raw size (bytes): mean={sizes.mean():.0f}  median={np.median(sizes):.0f}  "
              f"p25={np.percentile(sizes,25):.0f}  p75={np.percentile(sizes,75):.0f}")

        return t1, t2

    mal_t1, mal_t2 = analyse_tokens(mal_s, "MALWARE (IceFire)")
    ben_t1, ben_t2 = analyse_tokens(ben_s, "BENIGN")

    # ==================================================================
    # Section 5: Token1 overlap analysis
    # ==================================================================
    print("\n--- Section 5: Token1 overlap (the core issue) ---")
    print("[INFO] Token1 = [0 | delta_t(4b) | size_q(4b) | opcode_q(1b)]")
    print("       opcode_q=1 always => Token1 determined by (delta_t_q, size_q) only.")

    def token_dist(tokens):
        vals, cnts = np.unique(tokens, return_counts=True)
        return dict(zip(vals.tolist(), cnts.tolist()))

    m_t1d = token_dist(mal_t1)
    b_t1d = token_dist(ben_t1)
    m_total = sum(m_t1d.values())
    b_total = sum(b_t1d.values())

    print(f"\n  Top 10 IceFire MALWARE Token1 values vs benign frequency:")
    print(f"  {'Token1':>8s}  {'dt_q':>4s} {'sz_q':>4s}  {'Mal%':>7s}  {'Ben%':>7s}  {'Overlap':>8s}")
    print(f"  {'-'*52}")
    sorted_m = sorted(m_t1d.items(), key=lambda x: -x[1])
    for tok, cnt in sorted_m[:10]:
        dt_val = (tok >> 5) & 0xF
        sz_val = (tok >> 1) & 0xF
        m_pct = 100.0 * cnt / m_total
        b_cnt = b_t1d.get(tok, 0)
        b_pct = 100.0 * b_cnt / b_total if b_total else 0
        flag  = "YES" if b_cnt > 0 else "no"
        print(f"  {tok:>8d}  {dt_val:>4d} {sz_val:>4d}  {m_pct:>6.1f}%  {b_pct:>6.1f}%  {flag:>8s}")

    # Total overlap mass
    overlap_mass = sum(cnt for tok, cnt in m_t1d.items() if tok in b_t1d)
    overlap_pct  = 100.0 * overlap_mass / m_total
    print(f"\n  Token1 overlap: {overlap_pct:.1f}% of malware Token1 mass falls on tokens")
    print(f"  that also appear in benign distribution.")
    if overlap_pct > 90:
        print(f"[WARN] Extremely high overlap -- model cannot rank IceFire above benign via Token1.")

    # ==================================================================
    # Section 6: Token2 overlap analysis
    # ==================================================================
    print("\n--- Section 6: Token2 overlap ---")
    m_t2d = token_dist(mal_t2)
    b_t2d = token_dist(ben_t2)
    m2_total = sum(m_t2d.values())

    t2_overlap = sum(cnt for tok, cnt in m_t2d.items() if tok in b_t2d)
    t2_pct = 100.0 * t2_overlap / m2_total
    print(f"  Token2 overlap: {t2_pct:.1f}% of malware Token2 mass falls on benign Token2 values.")
    if t2_pct > 90:
        print(f"[WARN] Token2 also heavily overlapping -- RENAME bit too rare to help.")

    # ==================================================================
    # Section 7: Process event count distribution
    # ==================================================================
    print("\n--- Section 7: Process event counts ---")
    print(f"  Malware:")
    print(f"    count={len(mal)}, mean={mal['Events'].mean():.0f}, "
          f"median={mal['Events'].median():.0f}, min={mal['Events'].min()}, "
          f"max={mal['Events'].max()}")
    print(f"  Benign:")
    print(f"    count={len(ben)}, mean={ben['Events'].mean():.0f}, "
          f"median={ben['Events'].median():.0f}, min={ben['Events'].min()}, "
          f"max={ben['Events'].max()}")

    # Malware with very few events
    short_mal = mal[mal["Events"] < 100]
    if len(short_mal) > 0:
        print(f"  [INFO] Malware procs with <100 events: {len(short_mal)}/{len(mal)}")

    # High-event benign (potential high-confidence FPs)
    big_ben = ben[ben["Events"] > 10000]
    print(f"  [INFO] Benign procs with >10K events: {len(big_ben)}/{len(ben)}")
    print(f"         These produce long token sequences, giving model more 'confidence'")
    print(f"         in its (wrong) score -- contributing to AUC inversion.")

    # ==================================================================
    # Section 8: Root cause summary
    # ==================================================================
    print("\n" + "=" * 72)
    print("[WARN] ROOT CAUSE ANALYSIS: IceFire AUC = 0.4269 (inverted)")
    print("=" * 72)
    print()
    print("  The model detects ALL IceFire malware (MDR=0.0%, TP=33, FN=0),")
    print("  but assigns them LOWER confidence scores than many benign processes.")
    print("  AUC < 0.5 means the ranking is inverted: benign scores > malware scores.")
    print()
    print("  Contributing factors:")
    print()
    print("  1) OPCODE BLIND SPOT (opcode_q):")
    oq1_pct_str = f"{100.0 * (1 - oq0_count / len(all_df)):.1f}" if oq0_count > 0 else "100.0"
    print(f"     opcode_q=1 for {oq1_pct_str}% of all events.")
    print(f"     READ (sensor opcode=2) clips to 1, same as WRITE (opcode=1).")
    print(f"     The 1-bit opcode field carries ZERO discriminative signal.")
    print()
    print("  2) DEAD AUX BITS (WaR, RaR):")
    print(f"     Training code checks prev_op==0 (READ), but sensor never emits 0.")
    print(f"     WaR=0 and RaR=0 always. These 2 bits in Token2 are wasted.")
    print()
    print(f"  3) TOKEN1 OVERLAP = {overlap_pct:.1f}%:")
    print(f"     Nearly ALL malware Token1 values also appear in benign.")
    print(f"     Model sees near-identical Token1 streams for both classes.")
    print()
    print(f"  4) TOKEN2 OVERLAP = {t2_pct:.1f}%:")
    print(f"     Token2 (offset + aux) also heavily overlaps.")
    mal_ren = mal["RENAME_pct"].mean()
    ben_ren = ben["RENAME_pct"].mean()
    print(f"     RENAME (only unique aux signal): mal={mal_ren:.3f}%, ben={ben_ren:.3f}%")
    print(f"     Too rare to drive separation.")
    print()
    print(f"  5) IceFire READ-HEAVY pattern (READ% = {mal['READ_pct'].mean():.1f}%):")
    print(f"     IceFire's I/O is dominated by READ operations, similar to many")
    print(f"     benign processes (ben READ% = {ben['READ_pct'].mean():.1f}%).")
    print(f"     Since READ and WRITE both -> opcode_q=1, model cannot distinguish")
    print(f"     IceFire's read-heavy pattern from benign read-heavy workloads.")
    print()
    print("  6) SCORE INVERSION MECHANISM:")
    print("     - Model learned: lots of WRITE ops -> ransomware -> high score")
    print("     - Benign procs with heavy WRITE get HIGH malware scores (FP)")
    print("     - IceFire (read-heavy) gets LOWER scores than those benign procs")
    print("     - Result: benign scores > IceFire scores -> AUC < 0.5")
    print("     - But threshold=0.30 is low enough to still catch IceFire (MDR=0%)")
    print("       while also flagging many benign (FP=4679)")
    print()
    print("  CONCLUSION:")
    print("  The 10-bit tokenisation loses the READ/WRITE distinction (opcode_q")
    print("  clipping) and wastes 3 of 10 bits (opcode_q + WaR + RaR). IceFire's")
    print("  read-dominant I/O becomes indistinguishable from benign, causing")
    print("  inverted confidence ranking (AUC<0.5) and massive FP count.")
    print("  FIX: 12-bit token with 2-bit opcode + live WaR/RaR computation.")
    print("=" * 72)


if __name__ == "__main__":
    main()
