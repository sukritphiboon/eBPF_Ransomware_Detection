"""Cache diagnostic — answers 'why isn't pretokenize hitting cache?'

Runs in <5 seconds.  No tokenization, no parquet reads — just stat + filename
comparison between the cache directory and the current dataset.

Usage (Colab cell):
    !python ML_Pipeline/training/diagnose_cache.py \\
        --data-root "$DATASET_ROOT" \\
        --cache-dir /content/drive/MyDrive/tokenize_cache_v478 \\
        --per-path-cap 0
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lofo_pipeline import Config, discover_files, _cache_path_for_file  # noqa: E402


def _parse_cache_filename(name: str):
    """Parse cache file name → (parent, stem, size, cap_or_None).

    Format: {parent}__{stem}__{size}[__cap{N}].pt
    Robust to stems that themselves contain '__' (we split from the right).
    """
    if not name.endswith(".pt"):
        return None
    base = name[:-3]
    parts = base.rsplit("__", 3)
    cap = None
    if len(parts) >= 4 and parts[-1].startswith("cap"):
        try:
            cap = int(parts[-1][3:])
        except ValueError:
            return None
        size_str, stem_or_more, parent_or_more = parts[-2], parts[-3], "__".join(parts[:-3])
    elif len(parts) >= 3:
        size_str, stem_or_more, parent_or_more = parts[-1], parts[-2], "__".join(parts[:-2])
    else:
        return None
    try:
        size = int(size_str)
    except ValueError:
        return None
    return parent_or_more, stem_or_more, size, cap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--per-path-cap", type=int, default=0,
                   help="Cap value the LOFO/pretokenize run will use (default 0)")
    p.add_argument("--show", type=int, default=5,
                   help="Number of example mismatches to show (default 5)")
    args = p.parse_args()

    cache_dir = Path(args.cache_dir)
    cap = int(args.per_path_cap)

    print(f"\n=== Cache diagnostic ===")
    print(f"Data root:  {args.data_root}")
    print(f"Cache dir:  {cache_dir}")
    print(f"Cap:        {cap}")

    # 1. Cache inventory
    if not cache_dir.exists():
        print(f"\n❌ Cache dir does NOT exist — first run, no cache to hit.")
        print(f"   pretokenize will build all entries from scratch.")
        return

    cache_files = sorted(cache_dir.glob("*.pt"))
    if not cache_files:
        print(f"\n❌ Cache dir exists but is empty — first run.")
        return

    total_mb = sum(f.stat().st_size for f in cache_files) / 1e6
    print(f"\n[cache] {len(cache_files)} entries, {total_mb:.1f} MB total")

    # Index cache by (parent, stem) → list of (size, cap, filename)
    cache_index: dict[tuple, list] = defaultdict(list)
    cap_distribution = Counter()
    for cf in cache_files:
        parsed = _parse_cache_filename(cf.name)
        if parsed is None:
            continue
        parent, stem, size, file_cap = parsed
        cache_index[(parent, stem)].append((size, file_cap, cf.name))
        cap_distribution[file_cap] += 1

    print(f"[cache] cap distribution: {dict(cap_distribution)}")
    if cap not in cap_distribution and (cap == 0 and None not in cap_distribution):
        print(f"        ⚠️  Requested cap={cap} but no matching entries — guaranteed miss.")

    # 2. Walk current dataset and classify each parquet
    cfg = Config()
    parquets = discover_files(args.data_root, cfg)
    print(f"\n[scan]  {len(parquets)} parquets in current dataset")

    expected_cap = None if cap == 0 else cap
    n_exact_hit = 0
    n_size_mismatch = 0
    n_cap_mismatch = 0
    n_no_entry = 0

    examples = {"size": [], "cap": [], "missing": []}

    for fp in parquets:
        st = os.stat(fp)
        stem = os.path.basename(fp).replace(".parquet", "")
        parent = os.path.basename(os.path.dirname(fp))

        # Use the official function so we're 100% aligned with pretokenize
        expected = _cache_path_for_file(fp, cache_dir, per_path_cap=cap)
        if expected.exists():
            n_exact_hit += 1
            continue

        bucket = cache_index.get((parent, stem), [])
        if not bucket:
            n_no_entry += 1
            if len(examples["missing"]) < args.show:
                examples["missing"].append((parent, stem, st.st_size))
            continue

        # Same (parent, stem) exists — diagnose why expected doesn't match
        sizes_seen = sorted({s for s, _, _ in bucket})
        caps_seen = sorted({c for _, c, _ in bucket}, key=lambda x: (x is not None, x))
        size_in_cache = st.st_size in sizes_seen
        cap_in_cache  = expected_cap in caps_seen

        if not size_in_cache:
            n_size_mismatch += 1
            if len(examples["size"]) < args.show:
                examples["size"].append((parent, stem, st.st_size, sizes_seen))
        elif not cap_in_cache:
            n_cap_mismatch += 1
            if len(examples["cap"]) < args.show:
                examples["cap"].append((parent, stem, expected_cap, caps_seen))
        else:
            # Should not happen — both size and cap match but expected file missing
            n_no_entry += 1

    # 3. Summary
    print(f"\n=== Result ===")
    print(f"  ✅ exact hit:        {n_exact_hit:>5}/{len(parquets)}")
    print(f"  ⚠️  size mismatch:   {n_size_mismatch:>5}  (file bytes differ from cache)")
    print(f"  ⚠️  cap mismatch:    {n_cap_mismatch:>5}  (--per-path-cap differs)")
    print(f"  ❌ no cache entry:   {n_no_entry:>5}  (parent+stem never seen)")

    # 4. Diagnosis
    print(f"\n=== Diagnosis ===")
    if n_exact_hit == len(parquets):
        print("  All files would hit cache. If pretokenize is still slow, the")
        print("  bottleneck is somewhere else (Drive I/O? GIL?).")
    elif n_size_mismatch > n_no_entry and n_size_mismatch > n_cap_mismatch:
        print("  → ROOT CAUSE: file size differs.")
        print("  Dataset was re-uploaded / re-extracted with different parquet")
        print("  bytes (compression level, row-group size, etc.). Cache is stale.")
        print("  FIX: delete cache and rebuild, OR pin to the dataset version")
        print("       that matches the cache.")
    elif n_cap_mismatch > n_no_entry:
        print("  → ROOT CAUSE: --per-path-cap mismatch.")
        print(f"  Cache built without cap (or with different cap), now running")
        print(f"  with --per-path-cap={cap}. FIX: pretokenize with the same cap.")
    elif n_no_entry == len(parquets):
        print("  → ROOT CAUSE: cache is for a different dataset entirely.")
        print("  Parent folders / file stems don't match. FIX: rebuild cache.")
    else:
        print("  Mixed reasons — inspect examples below.")

    # 5. Examples
    if examples["size"]:
        print(f"\n--- Size mismatch examples (showing {len(examples['size'])}) ---")
        for parent, stem, cur_size, cache_sizes in examples["size"]:
            shown = cache_sizes[:3] + (["…"] if len(cache_sizes) > 3 else [])
            print(f"  {parent}/{stem}.parquet")
            print(f"    current size: {cur_size:>12,}")
            print(f"    cache sizes:  {shown}")
    if examples["cap"]:
        print(f"\n--- Cap mismatch examples ---")
        for parent, stem, want_cap, have_caps in examples["cap"]:
            print(f"  {parent}/{stem}.parquet  want={want_cap} have={have_caps}")
    if examples["missing"]:
        print(f"\n--- No-entry examples ---")
        for parent, stem, sz in examples["missing"]:
            print(f"  {parent}/{stem}.parquet  ({sz:,} bytes) — no (parent,stem) in cache")


if __name__ == "__main__":
    main()
