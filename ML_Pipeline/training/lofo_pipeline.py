"""LOFO training pipeline for v478.

Single-source-of-truth module.  Lifts verbatim patterns from
LOFO_test_BlackBasta.ipynb (per-process accumulation, streaming max-prob
eval, true-WRITE-bytes MBD3, per-epoch checkpoint) and routes tokenisation
through inference/batch_tokenizer so training shares the exact code path
as real-time inference.

Exposes:
    Config              - dataclass with all hyperparameters
    ProcessLevelDataset - tokenises via batch_tokenizer
    discover_files      - malware _filtered + benign original
    build_lofo_split    - 3-way LOFO split
    build_final_split   - 85/10/5 stratified (for production model)
    run_lofo_fold       - train + eval one fold, write <Family>.json
    train_final_model   - train across all 14 families
"""

from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INFERENCE = ROOT / "inference"
if str(INFERENCE) not in sys.path:
    sys.path.insert(0, str(INFERENCE))

from batch_tokenizer import REQUIRED_COLUMNS, tokenize_parquet_for_pid  # noqa: E402
from model_loader import Clear_uLSTM                                    # noqa: E402


ALL_FAMILIES_V478 = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]

SENSOR_WRITE_OPCODE = 1
MODEL_WRITE_OPCODE = 1


@dataclass
class Config:
    vocab_size: int = 1024
    embed_dim: int = 128
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.3

    chunk_size: int = 100
    batch_size: int = 1
    epochs: int = 10
    patience: int = 3
    lr: float = 1e-3
    grad_clip: float = 1.0
    decision_threshold: float = 0.30

    max_benign_procs: int = 5000
    val_benign_cap: int = 5000
    max_events_benign: int = 5000
    min_tokens_threshold: int = 10

    # BalancedEpochSampler: tokenize a larger benign pool and resample
    # max_benign_procs from it each epoch. 0 = disabled (fixed sampling,
    # legacy behavior). Set to e.g. 50000 to enable 10x coverage.
    benign_pool_size: int = 0

    # Per-(PID, Path Name) event cap applied at tokenization time.
    # Defeats log-spam dilution (Akira 0ee1d284 emits ~750K events to
    # its own self-log, drowning out ~20K real encryption events).
    # 0 = disabled.  Set to e.g. 100 to keep only the first 100 time-
    # ordered events per (PID, path).  Cache keys include the cap, so
    # switching values does not corrupt existing caches.
    per_path_event_cap: int = 0

    # Setup A (Ch4 §4.7.1 causal isolation): behavioural log-path-only cap.
    # When > 0, identifies the dominant path per PID (top path whose event
    # share exceeds log_path_share_threshold) and caps ONLY that path's
    # events to the cap value.  Other paths in the same PID are uncapped.
    # This isolates the log-spam factor from the volume / sequence-length /
    # class-balance factors that the broad per_path_event_cap conflates.
    # 0 = disabled.  Cache key uses __logcapN__shareTT suffix so Setup A
    # cache files coexist with baseline and per_path_event_cap caches.
    # Mutually exclusive with per_path_event_cap (run_lofo_fold raises).
    log_path_only_cap: int = 0
    log_path_share_threshold: float = 0.80

    # Use CLEAR-faithful WaR/RaR semantics (keep ALL read intervals per
    # path, scan full history for overlap).  Default False = legacy
    # last-read-only semantics.  Cache key includes __warclear suffix so
    # switching does not corrupt existing caches.
    war_clear: bool = False

    # Propagate LSTM hidden state across chunks within a single process
    # (TBPTT carry).  Default True = baseline behaviour.  Set False for
    # the "Without stateful hidden state" ablation (Ch4 §4.4): each chunk
    # is fed a fresh zero hidden, so per-process decisions cannot rely on
    # pre-encryption context.  Only the model loop is affected; tokenizer
    # output + per-process gradient accumulation are unchanged.  Ckpt
    # weights are format-compatible; train + eval must use the same value.
    stateful_hidden: bool = True

    pos_weight_min: float = 1.0
    pos_weight_max: float = 10.0

    seed: int = 42
    skip_files: Tuple[str, ...] = ("process_tree", "biosnoop_block_io")
    skip_path_substrings: Tuple[str, ...] = (
        "_backup_", "Benign_Only_backup", "schema_backup",
    )
    required_suffix: str = "_filtered"
    families: Tuple[str, ...] = tuple(ALL_FAMILIES_V478)


def _family_in_path(path: str, family: str) -> bool:
    marker_fwd = f"/{family}/"
    marker_bwd = f"\\{family}\\"
    return marker_fwd in path or marker_bwd in path


def _is_benign_path(path: str) -> bool:
    fname = os.path.basename(path).lower()
    return ("Benign" in path or "benign" in path or "balanced" in fname)


def _read_parquet_by_pids(
    fp: str,
    columns: List[str],
    pids: List[int],
) -> Dict[int, pd.DataFrame]:
    """Memory-safe parquet read: iterate row groups, group rows per PID.

    Returns {pid: DataFrame}.  Avoids a single giant concat so pandas does
    not invoke a ChunkedArray.take that OOMs on multi-GB malware files.
    Each per-PID frame is sort+concat'd independently and is typically a
    few MB to a few hundred MB (fits comfortably).
    """
    import pyarrow.parquet as pq

    pid_set = set(int(p) for p in pids)
    pf = pq.ParquetFile(fp)
    per_pid_parts: Dict[int, List[pd.DataFrame]] = {p: [] for p in pid_set}

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=columns)
        sub = tbl.to_pandas(types_mapper=None)
        del tbl
        if len(sub) == 0:
            continue
        sub = sub[sub["Process ID"].isin(pid_set)]
        if len(sub) == 0:
            continue
        for pid, grp in sub.groupby("Process ID"):
            per_pid_parts[int(pid)].append(grp)
        del sub
        gc.collect()

    out: Dict[int, pd.DataFrame] = {}
    for pid, parts in per_pid_parts.items():
        if not parts:
            continue
        if len(parts) == 1:
            out[pid] = parts[0]
        else:
            out[pid] = pd.concat(parts, ignore_index=True)
    del per_pid_parts
    gc.collect()
    return out


def _safe_torch_save(obj, path, max_retries: int = 15, delay: float = 20.0):
    """torch.save with retry on transient read-only filesystem errors.

    Kaggle's /kaggle/working occasionally remounts read-only briefly during
    long training sessions (observed 2026-05 in war_clear and chunk_ablation
    runs).  Sleeping and retrying typically succeeds because the RO window
    is short (seconds to minutes).  After max_retries the original error
    is re-raised so the caller can decide whether to abort the run.
    """
    import time as _time
    for attempt in range(max_retries):
        try:
            torch.save(obj, path)
            if attempt > 0:
                name = getattr(path, "name", str(path))
                print(f"  [save-retry] OK after {attempt+1} attempts: {name}")
            return
        except (OSError, RuntimeError) as e:
            msg = str(e).lower()
            if "read-only" in msg or "errno 30" in msg:
                if attempt < max_retries - 1:
                    name = getattr(path, "name", str(path))
                    print(f"  [save-retry] RO filesystem, retry {attempt+1}/"
                          f"{max_retries} in {delay:.0f}s: {name}")
                    _time.sleep(delay)
                    continue
            raise


def _scan_cache_path(fp: str, scan_cache_dir: Path) -> Path:
    # Per-file scan-result cache: stores [(pid, label), ...] derived from the
    # Process ID + Label columns of the parquet.  Same (parent, stem, size)
    # invariant as the tokenize cache so an invalidation event (refetched
    # parquet, schema change) trips both at once.
    st = os.stat(fp)
    stem = os.path.basename(fp).replace(".parquet", "")
    parent = os.path.basename(os.path.dirname(fp))
    return scan_cache_dir / f"scan__{parent}__{stem}__{st.st_size}.json"


def _scan_one_file(args):
    # multiprocessing.Pool worker.  Module-level so the function pickles.
    # Returns (file_path, [(pid:int, label:float), ...], error_or_None).
    fp, scan_cache_dir_str = args
    cache_file = None
    if scan_cache_dir_str:
        try:
            cache_file = _scan_cache_path(fp, Path(scan_cache_dir_str))
            if cache_file.exists():
                pairs = json.loads(cache_file.read_text())
                return fp, [(int(p), float(l)) for p, l in pairs], None
        except Exception:
            cache_file = None  # treat as miss, fall through to parquet read

    try:
        df = pd.read_parquet(fp, columns=["Process ID", "Label"])
        pairs = []
        for pid, grp in df.groupby("Process ID"):
            lbl = 1.0 if grp["Label"].max() > 0 else 0.0
            pairs.append((int(pid), float(lbl)))
        del df
    except Exception as e:
        return fp, [], str(e)

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(pairs))
            tmp.replace(cache_file)
        except Exception:
            pass  # scan cache is an optimisation; ignore write failures
    return fp, pairs, None


def _cache_path_for_file(fp: str, cache_dir: Path, per_path_cap: int = 0,
                         war_clear: bool = False,
                         log_path_only_cap: int = 0,
                         log_path_share_threshold: float = 0.80) -> Path:
    """Cache key = parent_dir + basename + size (+ cap if set, + warclear if set).

    Parent dir (RUN_<family>_<set>_<timestamp>) is unique per collection
    run, so the triple (parent, basename, size) is a reliable content
    identifier without mtime.  mtime changes across kagglehub
    re-extracts on fresh Colab sessions, which would otherwise
    invalidate a persistent Drive cache.

    per_path_cap (if > 0) is appended to the key so tokenized outputs
    with different caps never collide in cache.

    war_clear (if True) appends __warclear suffix so CLEAR-faithful WaR
    cache files coexist with legacy ones.

    log_path_only_cap (if > 0) appends __logcapN__shareTT so Setup A
    cache files coexist with baseline and per_path_event_cap caches.
    """
    st = os.stat(fp)
    stem = os.path.basename(fp).replace(".parquet", "")
    parent = os.path.basename(os.path.dirname(fp))
    key = f"{parent}__{stem}__{st.st_size}"
    if per_path_cap > 0:
        key += f"__cap{per_path_cap}"
    if war_clear:
        key += "__warclear"
    if log_path_only_cap > 0:
        # Threshold quantised to 2 decimals so cache key is stable.
        share_int = int(round(log_path_share_threshold * 100))
        key += f"__logcap{log_path_only_cap}__share{share_int}"
    return cache_dir / f"{key}.pt"


def _tokenize_file_cached(
    fp: str,
    required_cols: List[str],
    cache_dir: Optional[Path],
    per_path_cap: int = 0,
    war_clear: bool = False,
    log_path_only_cap: int = 0,
    log_path_share_threshold: float = 0.80,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read + tokenize EVERY PID in a parquet. Uses per-file cache if given.

    Returns {pid: (tokens_int32, sizes_int32, opcodes_int8)} for every PID
    found in the file, with Timestamp-sorted tokenisation applied.  Callers
    filter to the PIDs they actually want; caching whole files lets 14 LOFO
    folds share one ~800MB cache instead of regenerating 14 times.

    per_path_cap (if > 0) keeps only the first N time-ordered events per
    (PID, Path Name).  Defeats log-spam dilution where a malware variant
    emits hundreds of thousands of trivial writes to its own log file
    (see Akira 0ee1d284 analysis).  Applied BEFORE tokenization; cache
    key includes the cap so switching values does not corrupt cache.

    war_clear (if True) dispatches to batch_tokenizer_clear.tokenize_parquet_for_pid,
    which uses CLEAR-faithful WaR/RaR (full read history per path).  Cache key
    includes __warclear suffix so legacy and CLEAR-faithful caches coexist.
    """
    if war_clear:
        from batch_tokenizer_clear import tokenize_parquet_for_pid as _tok_fn
        # Q2=y: war_clear path REQUIRES pre-computed columns in parquet.
        # Add them to the column list passed to _read_parquet_by_pids.
        load_cols = list(required_cols)
        for c in ("WaR_clear", "RaR_clear"):
            if c not in load_cols:
                load_cols.append(c)
    else:
        _tok_fn = tokenize_parquet_for_pid
        load_cols = required_cols

    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cache_file = _cache_path_for_file(fp, cache_dir,
                                          per_path_cap=per_path_cap,
                                          war_clear=war_clear,
                                          log_path_only_cap=log_path_only_cap,
                                          log_path_share_threshold=log_path_share_threshold)
        if cache_file.exists():
            try:
                return torch.load(cache_file, weights_only=False)
            except Exception as e:
                print(f"  [WARN] cache read failed {cache_file.name}: {e}")

    scan = pd.read_parquet(fp, columns=["Process ID"])
    all_pids = [int(p) for p in scan["Process ID"].unique().tolist()]
    del scan
    gc.collect()

    pid_to_df = _read_parquet_by_pids(fp, load_cols, all_pids)
    out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, group in pid_to_df.items():
        group = group.sort_values("Timestamp")
        if per_path_cap > 0 and "Path Name" in group.columns:
            # Keep first N time-ordered events per unique path.
            group = group.groupby(
                "Path Name", sort=False, group_keys=False
            ).head(per_path_cap)
        elif log_path_only_cap > 0 and "Path Name" in group.columns:
            # Setup A: cap ONLY the dominant path when its share exceeds
            # log_path_share_threshold (matches Setup D "log-only writer"
            # definition).  Other paths within the same PID are uncapped.
            total = len(group)
            if total > 0:
                path_counts = group["Path Name"].value_counts()
                top_path = path_counts.index[0]
                top_share = float(path_counts.iloc[0]) / float(total)
                if top_share > log_path_share_threshold:
                    top_mask = group["Path Name"] == top_path
                    top_events = group.loc[top_mask].head(log_path_only_cap)
                    other_events = group.loc[~top_mask]
                    group = pd.concat(
                        [top_events, other_events], ignore_index=False
                    ).sort_values("Timestamp")
        tokens, sizes, opcodes = _tok_fn(group)
        out[int(pid)] = (tokens, sizes, opcodes)
    del pid_to_df
    gc.collect()

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".pt.tmp")
        _safe_torch_save(out, tmp)
        tmp.replace(cache_file)

    return out


def discover_files(data_root: str | Path, cfg: Config) -> List[str]:
    """Find filtered malware + original benign parquets under data_root."""
    data_root = str(data_root)
    all_parquets = sorted(
        glob.glob(os.path.join(data_root, "**", "*.parquet"), recursive=True)
    )
    selected: List[str] = []
    for f in all_parquets:
        fname = os.path.basename(f)
        if any(s in fname for s in cfg.skip_files):
            continue
        # Skip v478 pre-schema-unification backup dirs (see CLAUDE.md
        # "Session Update 2026-04-18 (Schema Unification)"); they shadow
        # real data with identical filenames.
        if any(s in f for s in cfg.skip_path_substrings):
            continue
        if _is_benign_path(f):
            # Benign: skip "_filtered" variants (we want the ORIGINAL
            # balanced_*.parquet).  Empty suffix -> keep whatever's there.
            if cfg.required_suffix and cfg.required_suffix in os.path.splitext(fname)[0]:
                continue
            selected.append(f)
            continue
        stem = os.path.splitext(fname)[0]
        # Malware: demand the suffix unless explicitly disabled.  Empty
        # suffix is used with pre-v478 datasets that have only
        # recording.parquet (no preprocess_filter stage).
        if not cfg.required_suffix or cfg.required_suffix in stem:
            selected.append(f)
    return selected


class ProcessLevelDataset(Dataset):
    """Tokenises parquet files via the shared batch_tokenizer path."""

    def __init__(
        self,
        file_list: List[str],
        cfg: Config,
        benign_cap: Optional[int],
        downsample_events: bool,
        seed: int,
        store_sizes: bool = False,
        desc_prefix: str = "",
        cache_dir: Optional[Path] = None,
        benign_pool_size: Optional[int] = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.store_sizes = store_sizes
        self.process_tokens: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []
        self.metadata: List[Tuple[str, int]] = []
        self.process_sizes: List[np.ndarray] = []
        self.process_opcodes: List[np.ndarray] = []

        # Active benign cap per epoch; pool_size (if larger) controls how
        # many benign procs are actually tokenized, so resample_benign()
        # can draw different subsets across epochs.
        self._benign_cap = int(benign_cap) if benign_cap else 0
        pool = int(benign_pool_size or 0)
        scan_cap = max(self._benign_cap, pool) or None
        self._pool_enabled = pool > 0 and pool > self._benign_cap

        benign_idx: List[Tuple[str, int]] = []
        malware_idx: List[Tuple[str, int]] = []

        # Scan-result cache lives next to the tokenize cache so an invalidation
        # event hits both at once.  Cache hit = no parquet read at all (~1ms).
        scan_cache_dir = (cache_dir / "scan_cache") if cache_dir is not None else None
        if scan_cache_dir is not None:
            scan_cache_dir.mkdir(parents=True, exist_ok=True)
        scan_cache_str = str(scan_cache_dir) if scan_cache_dir else ""

        # Pool size opt-in via env var to keep default behaviour unchanged.
        # Drive write throttling caps useful parallelism around 16; going
        # higher trips rate-limit retries without speeding the scan.
        try:
            n_scan_workers = max(1, int(os.environ.get("TRACE_SCAN_WORKERS", "1")))
        except ValueError:
            n_scan_workers = 1

        args_list = [(f, scan_cache_str) for f in file_list]
        results: List[Tuple[str, List[Tuple[int, float]], Optional[str]]] = []

        if n_scan_workers <= 1:
            for a in tqdm(args_list, desc=f"{desc_prefix}scan"):
                results.append(_scan_one_file(a))
        else:
            from multiprocessing import Pool
            with Pool(processes=n_scan_workers) as pool:
                for r in tqdm(pool.imap_unordered(_scan_one_file, args_list),
                              total=len(args_list),
                              desc=f"{desc_prefix}scan x{n_scan_workers}"):
                    results.append(r)

        for fp, pairs, err in results:
            if err is not None:
                print(f"  [WARN] scan skip {os.path.basename(fp)}: {err}")
                continue
            for pid, lbl in pairs:
                if lbl == 0.0:
                    benign_idx.append((fp, int(pid)))
                else:
                    malware_idx.append((fp, int(pid)))
        gc.collect()

        if scan_cap and len(benign_idx) > scan_cap:
            chosen = rng.choice(len(benign_idx), scan_cap, replace=False)
            benign_idx = [benign_idx[i] for i in sorted(chosen)]

        file_to_pids: Dict[str, List[int]] = defaultdict(list)
        fp_label: Dict[Tuple[str, int], float] = {}
        for fp, pid in benign_idx:
            file_to_pids[fp].append(pid)
            fp_label[(fp, pid)] = 0.0
        for fp, pid in malware_idx:
            file_to_pids[fp].append(pid)
            fp_label[(fp, pid)] = 1.0

        required = REQUIRED_COLUMNS + ["Label"]

        for fp, pids in tqdm(file_to_pids.items(), desc=f"{desc_prefix}load"):
            try:
                all_pid_tokens = _tokenize_file_cached(
                    fp, required, cache_dir,
                    per_path_cap=cfg.per_path_event_cap,
                    war_clear=cfg.war_clear,
                    log_path_only_cap=cfg.log_path_only_cap,
                    log_path_share_threshold=cfg.log_path_share_threshold,
                )
            except Exception as e:
                print(f"  [WARN] load skip {os.path.basename(fp)}: {e}")
                continue
            if not all_pid_tokens:
                continue

            try:
                for pid in pids:
                    pid = int(pid)
                    if pid not in all_pid_tokens:
                        continue
                    tokens, sizes, opcodes = all_pid_tokens[pid]
                    lbl = fp_label.get((fp, pid), 0.0)
                    if (downsample_events and lbl == 0.0
                            and len(sizes) > cfg.max_events_benign):
                        # 1 event == 2 tokens; truncate both consistently.
                        keep_events = cfg.max_events_benign
                        tokens = tokens[:keep_events * 2]
                        sizes = sizes[:keep_events]
                        opcodes = opcodes[:keep_events]
                    if len(tokens) < cfg.min_tokens_threshold:
                        continue
                    self.process_tokens.append(
                        torch.tensor(tokens, dtype=torch.long)
                    )
                    self.labels.append(torch.tensor(lbl, dtype=torch.float32))
                    self.metadata.append((os.path.basename(fp), pid))
                    if store_sizes:
                        self.process_sizes.append(sizes)
                        self.process_opcodes.append(opcodes)
            finally:
                del all_pid_tokens
                gc.collect()

        self._benign_positions: List[int] = [
            i for i, l in enumerate(self.labels) if l.item() == 0.0
        ]
        self._malware_positions: List[int] = [
            i for i, l in enumerate(self.labels) if l.item() == 1.0
        ]
        self._active_map: Optional[List[int]] = None
        if self._pool_enabled and len(self._benign_positions) > self._benign_cap:
            self.resample_benign(seed)
        self._refresh_counts()
        print(
            f"  [PKG] {len(self):,} procs | "
            f"B={self.n_benign:,} M={self.n_malware:,}"
        )
        if self._active_map is not None:
            print(
                f"  [POOL] benign_pool={len(self._benign_positions):,} "
                f"active_per_epoch={self._benign_cap:,}"
            )

    def _refresh_counts(self) -> None:
        if self._active_map is None:
            self.n_benign = len(self._benign_positions)
            self.n_malware = len(self._malware_positions)
        else:
            b = sum(1 for j in self._active_map if self.labels[j].item() == 0.0)
            self.n_benign = b
            self.n_malware = len(self._active_map) - b

    def resample_benign(self, seed: int) -> None:
        """Draw a fresh benign subset of size `_benign_cap` from the pool.

        Called once per training epoch (from the training loop). No-op when
        no larger pool was preloaded — the dataset then behaves identically
        to the legacy fixed-subsample version.
        """
        if not self._pool_enabled or not self._benign_cap:
            return
        pool_n = len(self._benign_positions)
        if pool_n <= self._benign_cap:
            self._active_map = sorted(self._benign_positions + self._malware_positions)
        else:
            rng = np.random.default_rng(seed)
            pick = rng.choice(pool_n, self._benign_cap, replace=False)
            sampled = [self._benign_positions[i] for i in pick]
            self._active_map = sorted(sampled + self._malware_positions)
        self._refresh_counts()

    def __len__(self) -> int:
        if self._active_map is None:
            return len(self.process_tokens)
        return len(self._active_map)

    def __getitem__(self, i):
        j = self._active_map[i] if self._active_map is not None else i
        if self.store_sizes:
            return (
                self.process_tokens[j],
                self.process_sizes[j],
                self.process_opcodes[j],
                self.labels[j],
            )
        return self.process_tokens[j], self.labels[j]


def build_lofo_split(
    all_files: List[str],
    unseen_family: str,
    cfg: Config,
) -> Tuple[List[str], List[str], List[str]]:
    benign_files = [f for f in all_files if _is_benign_path(f)]
    unseen_files = [f for f in all_files if _family_in_path(f, unseen_family)]
    known_malware = [
        f for f in all_files
        if f not in benign_files and f not in unseen_files
    ]

    b_trainval, b_test = train_test_split(
        benign_files, test_size=0.2, random_state=cfg.seed
    )
    b_train, b_val = train_test_split(
        b_trainval, test_size=0.125, random_state=cfg.seed
    )

    family_files: Dict[str, List[str]] = defaultdict(list)
    for f in known_malware:
        for fam in cfg.families:
            if fam == unseen_family:
                continue
            if _family_in_path(f, fam):
                family_files[fam].append(f)
                break

    m_train, m_val = [], []
    for fam in sorted(family_files.keys()):
        files = family_files[fam]
        if len(files) >= 5:
            ft, fv = train_test_split(
                files, test_size=0.2, random_state=cfg.seed
            )
        else:
            ft, fv = files, []
        m_train.extend(ft)
        m_val.extend(fv)

    train = b_train + m_train
    val = b_val + m_val
    test = b_test + unseen_files
    return train, val, test


def build_final_split(
    all_files: List[str],
    cfg: Config,
) -> Tuple[List[str], List[str], List[str]]:
    """85/10/5 stratified over all 14 families + benign for production model."""
    benign_files = [f for f in all_files if _is_benign_path(f)]
    malware_files = [f for f in all_files if f not in benign_files]

    b_tv, b_test = train_test_split(
        benign_files, test_size=0.05, random_state=cfg.seed
    )
    b_train, b_val = train_test_split(
        b_tv, test_size=0.10 / 0.95, random_state=cfg.seed
    )

    m_train, m_val, m_test = [], [], []
    for fam in cfg.families:
        fam_files = [f for f in malware_files if _family_in_path(f, fam)]
        if len(fam_files) < 5:
            m_train.extend(fam_files)
            continue
        ft_tv, ft_test = train_test_split(
            fam_files, test_size=0.05, random_state=cfg.seed
        )
        ft_train, ft_val = train_test_split(
            ft_tv, test_size=0.10 / 0.95, random_state=cfg.seed
        )
        m_train.extend(ft_train)
        m_val.extend(ft_val)
        m_test.extend(ft_test)

    return (b_train + m_train, b_val + m_val, b_test + m_test)


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            torch.tensor([1.0]).cuda()
            return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def _unwrap(model: nn.Module) -> nn.Module:
    # torch.compile() wraps a Module as OptimizedModule with a `_orig_mod`
    # attribute.  PyTorch 2.1+ makes .state_dict() / .load_state_dict()
    # transparent (no `_orig_mod.` key prefix), but older builds leak the
    # prefix and break cross-loading into uncompiled runs.  Calling
    # .state_dict() / .load_state_dict() through `_unwrap(model)` keeps
    # ckpt keys identical whether TRACE_TORCH_COMPILE is on or off.
    return getattr(model, "_orig_mod", model)


def _maybe_compile(model: nn.Module) -> nn.Module:
    # Gate via TRACE_TORCH_COMPILE=1 so the wrap is opt-in. Wrapper is
    # transparent to .state_dict() / .parameters() in PyTorch >= 2.1 so
    # existing ckpt save/load + optimizer construction keep working.
    #
    # Default mode='default' (NOT 'reduce-overhead') because chunk lengths
    # vary across processes - the last chunk of each process is shorter
    # than cfg.chunk_size*2.  CUDA Graphs (used by reduce-overhead) require
    # static shapes and would recompile per chunk size, negating the win.
    # Override via TRACE_COMPILE_MODE if shapes are known to be uniform.
    #
    # EMPIRICAL NOTE (verified 2026-05-15): torch.compile(mode='default')
    # showed NO measurable speedup on our workload. Reasons:
    #   - Clear_uLSTM is 182K params; dispatch overhead is small relative
    #     to actual GPU work, so kernel fusion saves little.
    #   - Last chunk per process has dynamic shape → recompile per shape.
    #   - LSTM forward already calls into cuDNN; little for compile to fuse.
    #   - Per-process gradient accumulation is sequential; no parallel ops
    #     for compile to batch.
    #   - Bottleneck is the Python loop between processes, not the GPU.
    # Gate left in place so a future PyTorch release can be re-tested without
    # reinstating the wrapper from scratch — but DO NOT default to enabled.
    if os.environ.get("TRACE_TORCH_COMPILE", "0") != "1":
        return model
    if not torch.cuda.is_available():
        print("  [compile] CUDA unavailable; skipping torch.compile")
        return model
    mode = os.environ.get("TRACE_COMPILE_MODE", "default")
    print(f"  [compile] torch.compile(mode={mode!r}); first epoch slower "
          f"(one-time). NOTE: empirically NO speedup verified 2026-05-15; "
          f"see memory/torch_compile_no_speedup_2026_05_15.md before relying on this.")
    return torch.compile(model, mode=mode)


def _pos_weight(n_benign: int, n_malware: int, cfg: Config) -> float:
    if n_malware == 0 or n_benign == 0:
        return 1.0
    ratio = n_benign / n_malware
    return min(max(cfg.pos_weight_min, ratio / 2.0), cfg.pos_weight_max)


def _evaluate_full(model, dataset, device, cfg: Config):
    """Streaming max-prob evaluation + ROC-AUC + CM."""
    model.eval()
    probs: List[float] = []
    preds: List[int] = []
    labels: List[int] = []

    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc="eval", leave=False):
            item = dataset[i]
            if dataset.store_sizes:
                tokens, _s, _o, label = item
            else:
                tokens, label = item
            tokens_gpu = tokens.unsqueeze(0).to(device)
            hidden = None
            max_prob = 0.0
            for start in range(0, tokens_gpu.shape[1], cfg.chunk_size * 2):
                chunk = tokens_gpu[:, start:start + cfg.chunk_size * 2]
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                if cfg.stateful_hidden:
                    hidden = (hidden[0].detach(), hidden[1].detach())
                else:
                    hidden = None
                p = torch.sigmoid(logits).item()
                if p > max_prob:
                    max_prob = p
            pred = 1 if max_prob >= cfg.decision_threshold else 0
            probs.append(max_prob)
            preds.append(pred)
            labels.append(int(label.item()))

    auc = 0.0
    if len(set(labels)) > 1:
        auc = roc_auc_score(labels, probs)

    tp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 1)
    fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
    fp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 0)
    tn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    metrics = {
        "AUC": round(auc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    return metrics, labels, preds, probs


def _compute_mdr_mbd3(model, dataset, device, cfg: Config):
    """Streaming MDR + MBD3 (true WRITE bytes up to first alert).

    Returns
    -------
    mdr : float
        Miss-detection rate, FN / (TP+FN) × 100.
    mbd3 : float
        P75 of bytes_to_detect across detected (TP) malware processes,
        or +inf if no detections.
    tp, fn : int
    per_process_mbd3_kb : List[Optional[float]]
        One entry per malware-labelled test process, in dataset iteration
        order. KB-to-first-alert if detected; ``None`` if missed (FN).
        Used for Fig 4.6 (CDF) and Fig 4.7 (bytes-to-detection histogram).
    per_process_metadata : List[Tuple[str, int]]
        (filename, pid) for each entry above; positionally aligned with
        ``per_process_mbd3_kb`` so Ch4 figures can group / colour by PID
        or by run.
    """
    model.eval()
    tp = fn = 0
    bytes_to_detect: List[int] = []
    per_process_mbd3_kb: List[Optional[float]] = []
    per_process_metadata: List[Tuple[str, int]] = []

    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            if not dataset.store_sizes:
                raise RuntimeError(
                    "compute_mdr_mbd3 requires store_sizes=True on test dataset"
                )
            tokens, sizes_arr, opcodes_arr, label = item
            if label.item() == 0.0:
                continue

            tokens_gpu = tokens.unsqueeze(0).to(device)
            hidden = None
            detected = False
            write_bytes_cum = 0
            write_bytes_at_detect = 0
            event_idx = 0

            for start in range(0, tokens_gpu.shape[1], cfg.chunk_size * 2):
                chunk = tokens_gpu[:, start:start + cfg.chunk_size * 2]
                if chunk.shape[1] == 0:
                    break
                n_events_this_chunk = chunk.shape[1] // 2

                logits, hidden = model(chunk, hidden)
                if cfg.stateful_hidden:
                    hidden = (hidden[0].detach(), hidden[1].detach())
                else:
                    hidden = None
                prob = torch.sigmoid(logits).item()

                end_idx = min(event_idx + n_events_this_chunk, len(sizes_arr))
                chunk_sizes = sizes_arr[event_idx:end_idx]
                chunk_opcodes = opcodes_arr[event_idx:end_idx]
                write_mask = (chunk_opcodes == MODEL_WRITE_OPCODE)
                write_bytes_cum += int(np.sum(chunk_sizes[write_mask]))
                event_idx = end_idx

                if prob >= cfg.decision_threshold and not detected:
                    detected = True
                    write_bytes_at_detect = write_bytes_cum
                    bytes_to_detect.append(write_bytes_cum)

            if detected:
                tp += 1
                # Snapshot at FIRST ALERT, not the end-of-process cumulative —
                # appending write_bytes_cum here counted every write AFTER the
                # alert too (Sodinokibi: 146 GB total vs 4 MB at detection).
                per_process_mbd3_kb.append(round(write_bytes_at_detect / 1024.0, 3))
            else:
                fn += 1
                per_process_mbd3_kb.append(None)
            per_process_metadata.append(dataset.metadata[i])

    total = tp + fn
    mdr = fn / total * 100 if total > 0 else 0.0
    mbd3 = (
        float(np.percentile(bytes_to_detect, 75))
        if bytes_to_detect else float("inf")
    )
    return mdr, mbd3, tp, fn, per_process_mbd3_kb, per_process_metadata


def _train_epoch(model, dataset, optimizer, criterion, device, cfg: Config,
                 epoch_seed: int, tag: str):
    model.train()
    total_loss = 0.0
    g = torch.Generator().manual_seed(epoch_seed)
    indices = torch.randperm(len(dataset), generator=g).tolist()
    for idx in tqdm(indices, desc=tag, leave=False):
        tokens, label = dataset[idx]
        tokens = tokens.unsqueeze(0).to(device)
        label = label.unsqueeze(0).to(device)
        hidden = None
        proc_loss = 0.0
        n_chunks = 0
        optimizer.zero_grad()
        for start in range(0, tokens.shape[1], cfg.chunk_size * 2):
            chunk = tokens[:, start:start + cfg.chunk_size * 2]
            if chunk.shape[1] == 0:
                break
            logits, hidden = model(chunk, hidden)
            if cfg.stateful_hidden:
                hidden = (hidden[0].detach(), hidden[1].detach())
            else:
                hidden = None
            loss = criterion(logits, label)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            proc_loss += loss.item()
            n_chunks += 1
        if n_chunks > 0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad /= n_chunks
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        total_loss += proc_loss / max(n_chunks, 1)
    return total_loss / max(len(dataset), 1)


def _val_loss(model, dataset, criterion, device, cfg: Config, tag: str):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for item in tqdm(dataset, desc=tag, leave=False):
            if dataset.store_sizes:
                tokens, _s, _o, label = item
            else:
                tokens, label = item
            tokens = tokens.unsqueeze(0).to(device)
            label = label.unsqueeze(0).to(device)
            hidden = None
            proc_loss = 0.0
            n_chunks = 0
            for start in range(0, tokens.shape[1], cfg.chunk_size * 2):
                chunk = tokens[:, start:start + cfg.chunk_size * 2]
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                if cfg.stateful_hidden:
                    hidden = (hidden[0].detach(), hidden[1].detach())
                else:
                    hidden = None
                chunk_loss = criterion(logits, label)
                if torch.isfinite(chunk_loss):
                    proc_loss += chunk_loss.item()
                    n_chunks += 1
            total += proc_loss / max(n_chunks, 1)
    return total / max(len(dataset), 1)


def run_lofo_fold(
    family: str,
    cfg: Config,
    data_root: str | Path,
    out_dir: str | Path,
    ckpt_dir: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    max_benign_override: Optional[int] = None,
    cache_dir: Optional[str | Path] = None,
) -> Dict:
    cache_dir = Path(cache_dir) if cache_dir else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Setup A mutex: per_path_event_cap (uniform) and log_path_only_cap
    # (behavioural) are mutually exclusive — running both at once would
    # double-cap the dominant path and erase the controlled-ablation
    # distinction.  Caller must pick one.
    if cfg.per_path_event_cap > 0 and cfg.log_path_only_cap > 0:
        raise ValueError(
            "per_path_event_cap and log_path_only_cap are mutually exclusive; "
            "set exactly one to a positive value."
        )
    if cfg.log_path_only_cap > 0:
        if not (0.0 < cfg.log_path_share_threshold < 1.0):
            raise ValueError(
                "log_path_share_threshold must be in (0, 1); got "
                f"{cfg.log_path_share_threshold!r}"
            )

    epochs = epochs_override or cfg.epochs
    benign_cap = max_benign_override or cfg.max_benign_procs
    eval_benign_cap = (max_benign_override
                       if max_benign_override is not None
                       else cfg.val_benign_cap)

    print(f"\n{'='*60}\n  LOFO Fold: Unseen = {family}\n{'='*60}")

    all_files = discover_files(data_root, cfg)
    train_files, val_files, test_files = build_lofo_split(all_files, family, cfg)
    print(f"  Train:{len(train_files)} Val:{len(val_files)} Test:{len(test_files)}")

    train_ds = ProcessLevelDataset(
        train_files, cfg, benign_cap=benign_cap,
        downsample_events=True, seed=cfg.seed,
        store_sizes=False, desc_prefix="train ", cache_dir=cache_dir,
        benign_pool_size=cfg.benign_pool_size,
    )
    val_ds = ProcessLevelDataset(
        val_files, cfg, benign_cap=eval_benign_cap,
        downsample_events=True, seed=cfg.seed + 1,
        store_sizes=False, desc_prefix="val ", cache_dir=cache_dir,
    )
    test_ds = ProcessLevelDataset(
        test_files, cfg, benign_cap=eval_benign_cap,
        downsample_events=False, seed=cfg.seed + 2,
        store_sizes=True, desc_prefix="test ", cache_dir=cache_dir,
    )

    device = _pick_device()
    pw = _pos_weight(train_ds.n_benign, train_ds.n_malware, cfg)
    print(f"  device={device} pos_weight={pw:.2f}")

    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=1, factor=0.5
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pw], device=device)
    )

    best_val = float("inf")
    patience_count = 0
    start_epoch = 0
    finished_training = False
    latest_path = ckpt_dir / f"{family}_latest.pth"
    best_path = ckpt_dir / f"{family}_best.pth"

    # Mid-fold resume: pick up where a previous session left off.
    if latest_path.exists():
        try:
            st = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model_state"])
            optimizer.load_state_dict(st["optimizer_state"])
            scheduler.load_state_dict(st["scheduler_state"])
            start_epoch = int(st["epoch"])
            best_val = float(st["best_val"])
            patience_count = int(st["patience_count"])
            finished_training = bool(st.get("finished_training", False))
            model.to(device)
            marker = "finished" if finished_training else f"resume epoch {start_epoch+1}"
            print(f"  [RESUME] {marker}; best_val={best_val:.4f} "
                  f"patience={patience_count}/{cfg.patience}")
        except Exception as e:
            print(f"  [WARN] could not load {latest_path}: {e}; starting fresh")
            start_epoch = 0
            best_val = float("inf")
            patience_count = 0
            finished_training = False

    # Wrap with torch.compile AFTER resume so load_state_dict above sees the
    # raw (unwrapped) keys saved by previous epochs.  No-op unless
    # TRACE_TORCH_COMPILE=1 is set.
    model = _maybe_compile(model)

    # Initialise epoch so `epochs_run` (line ~1012) is defined even when the
    # training loop never iterates — happens on resume when ckpt has
    # finished_training=True and start_epoch >= epochs.  epoch+1 then evaluates
    # to start_epoch which equals the number of completed epochs.
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        if finished_training:
            break
        # BalancedEpochSampler: draw a fresh benign subset from the pool for
        # this epoch. No-op when cfg.benign_pool_size <= benign_cap.
        train_ds.resample_benign(cfg.seed + 1000 + epoch)
        t0 = time.time()
        train_loss = _train_epoch(
            model, train_ds, optimizer, criterion, device, cfg,
            cfg.seed + epoch, tag=f"E{epoch+1} train",
        )
        val_loss = _val_loss(
            model, val_ds, criterion, device, cfg, tag=f"E{epoch+1} val"
        )
        scheduler.step(val_loss)

        epoch_min = (time.time() - t0) / 60.0
        print(
            f"  Epoch {epoch+1}/{epochs}  train={train_loss:.4f} "
            f"val={val_loss:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"{epoch_min:.1f} min"
        )

        state = {k: v.cpu().clone() for k, v in _unwrap(model).state_dict().items()}
        ckpt_path = ckpt_dir / f"{family}_epoch{epoch+1}.pth"
        _safe_torch_save({
            "epoch": epoch + 1,
            "model_state": state,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "unseen_family": family,
            "config": {
                "vocab_size": cfg.vocab_size,
                "embed_dim": cfg.embed_dim,
                "hidden_size": cfg.hidden_size,
                "num_layers": cfg.num_layers,
                "threshold": cfg.decision_threshold,
                "dataset": "v478 recording_filtered + benign original",
                "mbd3_method": "true_write_bytes",
                "tokenization_path": "inference.batch_tokenizer",
                "stateful_hidden": cfg.stateful_hidden,
            },
        }, ckpt_path)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            patience_count = 0
            _safe_torch_save(
                {"model_state": state, "epoch": epoch + 1,
                 "unseen_family": family, "best_val_loss": best_val},
                best_path,
            )
        else:
            patience_count += 1

        # Atomic overwrite so a torn write never leaves a corrupt latest.
        tmp_latest = latest_path.with_suffix(".pth.tmp")
        _safe_torch_save({
            "epoch": epoch + 1,
            "model_state": state,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val": best_val,
            "patience_count": patience_count,
            "finished_training": False,
            "unseen_family": family,
        }, tmp_latest)
        tmp_latest.replace(latest_path)

        if not improved and patience_count >= cfg.patience:
            print(f"  [STOP] early stop at epoch {epoch+1}")
            break

    # Mark training phase complete so a later restart jumps straight to eval.
    if latest_path.exists():
        st = torch.load(latest_path, map_location="cpu", weights_only=False)
        st["finished_training"] = True
        tmp = latest_path.with_suffix(".pth.tmp")
        _safe_torch_save(st, tmp)
        tmp.replace(latest_path)

    # Load best checkpoint for test-time evaluation.
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(best_ckpt["model_state"])
    model.to(device)

    metrics, labels, preds, probs = _evaluate_full(model, test_ds, device, cfg)
    (mdr, mbd3, mdr_tp, mdr_fn,
     per_process_mbd3_kb, per_process_mbd3_metadata) = _compute_mdr_mbd3(
        model, test_ds, device, cfg
    )
    metrics["MDR"] = round(mdr, 2)
    metrics["MBD3_bytes"] = None if mbd3 == float("inf") else int(mbd3)
    metrics["MBD3_KB"] = (
        None if mbd3 == float("inf") else round(mbd3 / 1024, 1)
    )

    consistent = (metrics["TP"] == mdr_tp and metrics["FN"] == mdr_fn)
    metrics["metrics_consistent"] = consistent
    if not consistent:
        print(
            f"  [WARN] metric mismatch: evaluate_full TP={metrics['TP']} "
            f"FN={metrics['FN']}  vs  mdr TP={mdr_tp} FN={mdr_fn}"
        )
    assert consistent, (
        "evaluate_full and compute_mdr_mbd3 must return identical TP/FN "
        "(both use streaming max-prob on the same test set)."
    )

    cm = confusion_matrix(labels, preds).tolist()
    result = {
        "family": family,
        "metrics": metrics,
        "labels": labels,
        "preds": preds,
        "probs": probs,
        "metadata": [list(m) for m in test_ds.metadata],
        "confusion_matrix": cm,
        # Per-malware-process MBD3 (KB), one entry per malware-labelled
        # test process in dataset iteration order. None means the model
        # missed the process (FN); a number is bytes-to-first-alert / 1024.
        # Used by Ch4 Fig 4.6 (CDF) and Fig 4.7 (bytes-to-detection histogram).
        "per_process_mbd3_kb": per_process_mbd3_kb,
        "per_process_mbd3_metadata": [list(m) for m in per_process_mbd3_metadata],
        "train_procs": {"benign": train_ds.n_benign,
                        "malware": train_ds.n_malware},
        "pos_weight": round(pw, 3),
        "epochs_run": epoch + 1,
        "best_val_loss": round(best_val, 4),
        "config": {
            "chunk_size": cfg.chunk_size,
            "epochs_budget": epochs,
            "patience": cfg.patience,
            "lr": cfg.lr,
            "decision_threshold": cfg.decision_threshold,
            "max_benign_procs": benign_cap,
            "max_events_benign": cfg.max_events_benign,
            "seed": cfg.seed,
            "tokenization_path": "inference.batch_tokenizer",
            "stateful_hidden": cfg.stateful_hidden,
            "war_clear": cfg.war_clear,
            "per_path_event_cap": cfg.per_path_event_cap,
            "log_path_only_cap": cfg.log_path_only_cap,
            "log_path_share_threshold": cfg.log_path_share_threshold,
        },
    }
    json_path = out_dir / f"{family}.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"  [SAVE] {json_path}")
    print(
        f"  RESULT {family}: MDR={metrics['MDR']}% AUC={metrics['AUC']} "
        f"TP={metrics['TP']} FN={metrics['FN']} "
        f"FP={metrics['FP']} TN={metrics['TN']}"
    )

    del train_ds, val_ds, test_ds, model, optimizer, scheduler, criterion
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def train_final_model(
    cfg: Config,
    data_root: str | Path,
    out_path: str | Path,
    ckpt_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
) -> Path:
    """Train on all 14 families (85/10/5 stratified) for production."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else out_path.parent / "ckpt_final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir else None

    print(f"\n{'='*60}\n  FINAL MODEL (all 14 families)\n{'='*60}")
    all_files = discover_files(data_root, cfg)
    train_files, val_files, test_files = build_final_split(all_files, cfg)
    print(f"  Train:{len(train_files)} Val:{len(val_files)} Test:{len(test_files)}")

    train_ds = ProcessLevelDataset(
        train_files, cfg, benign_cap=cfg.max_benign_procs,
        downsample_events=True, seed=cfg.seed,
        store_sizes=False, desc_prefix="train ", cache_dir=cache_dir,
        benign_pool_size=cfg.benign_pool_size,
    )
    val_ds = ProcessLevelDataset(
        val_files, cfg, benign_cap=cfg.val_benign_cap,
        downsample_events=True, seed=cfg.seed + 1,
        store_sizes=False, desc_prefix="val ", cache_dir=cache_dir,
    )

    device = _pick_device()
    pw = _pos_weight(train_ds.n_benign, train_ds.n_malware, cfg)
    print(f"  device={device} pos_weight={pw:.2f}")

    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size, cfg.num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=1, factor=0.5
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pw], device=device)
    )

    best_val = float("inf")
    patience_count = 0
    start_epoch = 0
    finished_training = False
    latest_path = ckpt_dir / "final_latest.pth"
    best_path = ckpt_dir / "final_best.pth"

    if latest_path.exists():
        try:
            st = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model_state"])
            optimizer.load_state_dict(st["optimizer_state"])
            scheduler.load_state_dict(st["scheduler_state"])
            start_epoch = int(st["epoch"])
            best_val = float(st["best_val"])
            patience_count = int(st["patience_count"])
            finished_training = bool(st.get("finished_training", False))
            model.to(device)
            marker = "finished" if finished_training else f"resume epoch {start_epoch+1}"
            print(f"  [RESUME] final; {marker}; best_val={best_val:.4f} "
                  f"patience={patience_count}/{cfg.patience}")
        except Exception as e:
            print(f"  [WARN] could not load {latest_path}: {e}; starting fresh")
            start_epoch = 0
            best_val = float("inf")
            patience_count = 0
            finished_training = False

    # Wrap with torch.compile AFTER resume so load_state_dict above sees the
    # raw (unwrapped) keys saved by previous epochs.  No-op unless
    # TRACE_TORCH_COMPILE=1 is set.
    model = _maybe_compile(model)

    for epoch in range(start_epoch, cfg.epochs):
        if finished_training:
            break
        train_ds.resample_benign(cfg.seed + 1000 + epoch)
        t0 = time.time()
        train_loss = _train_epoch(
            model, train_ds, optimizer, criterion, device, cfg,
            cfg.seed + epoch, tag=f"final E{epoch+1} train",
        )
        val_loss = _val_loss(
            model, val_ds, criterion, device, cfg, tag=f"final E{epoch+1} val"
        )
        scheduler.step(val_loss)
        epoch_min = (time.time() - t0) / 60.0
        print(
            f"  Epoch {epoch+1}/{cfg.epochs}  train={train_loss:.4f} "
            f"val={val_loss:.4f}  {epoch_min:.1f} min"
        )

        state = {k: v.cpu().clone() for k, v in _unwrap(model).state_dict().items()}
        _safe_torch_save(
            {"epoch": epoch + 1, "model_state": state,
             "train_loss": train_loss, "val_loss": val_loss},
            ckpt_dir / f"final_epoch{epoch+1}.pth",
        )
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            patience_count = 0
            _safe_torch_save(
                {"model_state": state, "epoch": epoch + 1,
                 "best_val_loss": best_val},
                best_path,
            )
        else:
            patience_count += 1

        tmp_latest = latest_path.with_suffix(".pth.tmp")
        _safe_torch_save({
            "epoch": epoch + 1,
            "model_state": state,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val": best_val,
            "patience_count": patience_count,
            "finished_training": False,
        }, tmp_latest)
        tmp_latest.replace(latest_path)

        if not improved and patience_count >= cfg.patience:
            print(f"  [STOP] early stop at epoch {epoch+1}")
            break

    if latest_path.exists():
        st = torch.load(latest_path, map_location="cpu", weights_only=False)
        st["finished_training"] = True
        tmp = latest_path.with_suffix(".pth.tmp")
        _safe_torch_save(st, tmp)
        tmp.replace(latest_path)

    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        best_state = best_ckpt["model_state"]
    else:
        best_state = {k: v.cpu().clone() for k, v in _unwrap(model).state_dict().items()}

    _safe_torch_save({
        "model_state": best_state,
        "best_val_loss": best_val,
        "config": {
            "vocab_size": cfg.vocab_size,
            "embed_dim": cfg.embed_dim,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "threshold": cfg.decision_threshold,
            "dataset": "v478 all 14 families",
            "tokenization_path": "inference.batch_tokenizer",
            "stateful_hidden": cfg.stateful_hidden,
        },
        "families": list(cfg.families),
    }, out_path)
    print(f"  [SAVE] final model -> {out_path}")
    return out_path
