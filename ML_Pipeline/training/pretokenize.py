"""CLI: populate per-file tokenisation cache on CPU (parallelised).

Run this BEFORE spinning up a GPU session so the slow CPU-bound load
phase (~18 min/fold on 550 parquets) happens once, not once per fold.
14 LOFO folds share one cache (keyed by basename+size+mtime).

Example (local or Kaggle CPU kernel):
    python ML_Pipeline/training/pretokenize.py \\
        --data-root dataset_final_for_ai \\
        --cache-dir ML_Pipeline/logs/tokenize_cache_v478 \\
        --workers 4

CLEAR-faithful WaR variant (separate cache namespace):
    python ML_Pipeline/training/pretokenize.py \\
        --data-root dataset_final_for_ai \\
        --cache-dir ML_Pipeline/logs/tokenize_cache_v478 \\
        --war-clear --workers 4

Any LOFO run then adds `--cache-dir ML_Pipeline/logs/tokenize_cache_v478`
and hits cache on every file, turning the load phase into <10 s.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lofo_pipeline import (  # noqa: E402
    REQUIRED_COLUMNS,
    Config,
    _cache_path_for_file,
    _tokenize_file_cached,
    discover_files,
)


def _pretokenize_one(fp, required_cols, cache_dir, per_path_cap, war_clear):
    """Worker for multiprocessing.Pool.  Module-level so it pickles."""
    cache_dir = Path(cache_dir)
    try:
        before = _cache_path_for_file(
            fp, cache_dir, per_path_cap=per_path_cap, war_clear=war_clear
        ).exists()
        _tokenize_file_cached(fp, required_cols, cache_dir,
                              per_path_cap=per_path_cap,
                              war_clear=war_clear)
        return (Path(fp).name, "hit" if before else "built", None)
    except Exception as e:
        return (Path(fp).name, "fail", str(e))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Silently skip files whose cache entry exists")
    parser.add_argument("--per-path-cap", type=int, default=0,
                        help="Cap events per (PID, Path Name) at tokenization "
                             "time (e.g. 100) to mitigate log-spam dilution. "
                             "Cache keys include the cap, so pretokenising "
                             "with cap=100 populates *__cap100.pt entries "
                             "that a matching LOFO run (--per-path-cap 100) "
                             "will hit.  0 = no cap (legacy cache key).")
    parser.add_argument("--war-clear", action="store_true",
                        help="Use CLEAR-faithful WaR/RaR (full read history "
                             "per path; CLEAR paper §2.1+§4) instead of the "
                             "legacy last-read-only semantic.  Cache key gets "
                             "__warclear suffix so files coexist with legacy "
                             "cache.  A LOFO run must set Config.war_clear=True "
                             "to consume the matching cache.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Worker processes for multiprocessing.Pool. "
                             "0 = auto (cpu_count).  1 = serial (legacy).  "
                             "Kaggle has 4 vCPU; --workers 4 utilises all 4 "
                             "cores instead of single-thread.")
    args = parser.parse_args()

    cfg = Config()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_path_cap = int(args.per_path_cap)
    war_clear = bool(args.war_clear)
    n_workers = args.workers if args.workers > 0 else cpu_count()

    files = discover_files(args.data_root, cfg)
    print(f"[scan] {len(files)} parquets under {args.data_root}")
    print(f"[pool] using {n_workers} workers (cpu_count={cpu_count()})")
    if per_path_cap > 0:
        print(f"[cap]  per_path_event_cap = {per_path_cap} "
              f"(cache key suffix __cap{per_path_cap})")
    if war_clear:
        print(f"[war]  CLEAR-faithful WaR/RaR (cache key suffix __warclear)")

    required = REQUIRED_COLUMNS + ["Label"]

    n_hit = n_built = n_fail = 0
    fail_msgs = []

    if n_workers <= 1:
        # Serial path (legacy behaviour, useful for debugging)
        for fp in tqdm(files, desc="pretokenize"):
            name, status, err = _pretokenize_one(
                fp, required, str(cache_dir), per_path_cap, war_clear
            )
            if status == "hit":
                n_hit += 1
            elif status == "built":
                n_built += 1
            else:
                n_fail += 1
                fail_msgs.append((name, err))
    else:
        fn = partial(_pretokenize_one,
                     required_cols=required,
                     cache_dir=str(cache_dir),
                     per_path_cap=per_path_cap,
                     war_clear=war_clear)
        with Pool(processes=n_workers) as pool:
            for name, status, err in tqdm(
                pool.imap_unordered(fn, files, chunksize=1),
                total=len(files),
                desc="pretokenize",
            ):
                if status == "hit":
                    n_hit += 1
                elif status == "built":
                    n_built += 1
                else:
                    n_fail += 1
                    fail_msgs.append((name, err))

    for name, err in fail_msgs:
        print(f"  [WARN] fail {name}: {err}")

    print(f"\n[done] hit={n_hit}  built={n_built}  failed={n_fail}  "
          f"workers={n_workers}  cache={cache_dir}")


def _cache_exists(fp: str, cache_dir: Path, per_path_cap: int = 0,
                  war_clear: bool = False) -> bool:
    return _cache_path_for_file(fp, cache_dir,
                                per_path_cap=per_path_cap,
                                war_clear=war_clear).exists()


if __name__ == "__main__":
    main()
