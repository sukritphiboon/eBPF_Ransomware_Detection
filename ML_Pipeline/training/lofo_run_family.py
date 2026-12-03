"""CLI: run one LOFO fold.

Example:
    python ML_Pipeline/training/lofo_run_family.py \
        --family Akira \
        --data-root dataset_final_for_ai \
        --out ML_Pipeline/logs/lofo_v478 \
        --resume --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lofo_pipeline import ALL_FAMILIES_V478, Config, run_lofo_fold  # noqa: E402


RESULT_REQUIRED_KEYS = {"family", "metrics", "labels", "preds", "probs"}


def _is_valid_result(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return False
    if not RESULT_REQUIRED_KEYS.issubset(data.keys()):
        return False
    if "MDR" not in data["metrics"]:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=ALL_FAMILIES_V478)
    parser.add_argument("--data-root", required=True,
                        help="Path to dataset_final_for_ai (or symlink)")
    parser.add_argument("--out", required=True,
                        help="Output dir for <Family>.json + ckpt/")
    parser.add_argument("--resume", action="store_true",
                        help="Skip if <out>/<family>.json already exists + valid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs (smoke test)")
    parser.add_argument("--max-benign", type=int, default=None,
                        help="Override MAX_BENIGN_PROCS (smoke test)")
    parser.add_argument("--pos-weight-max", type=float, default=None,
                        help="Override pos_weight cap (Config.pos_weight_max, "
                             "default 10.0). Used by the D.2.4 sensitivity "
                             "sweep. Config override only — does not change the "
                             "pos_weight formula, only its ceiling.")
    parser.add_argument("--benign-pool-size", type=int, default=None,
                        help="Enable BalancedEpochSampler: tokenize this many "
                             "benign procs and resample max-benign per epoch. "
                             "Must be > max-benign. 0 or unset = legacy fixed "
                             "sampling.")
    parser.add_argument("--per-path-cap", type=int, default=None,
                        help="Cap events per (PID, Path Name) at tokenization "
                             "time (e.g. 100) to mitigate log-spam dilution "
                             "as seen in Akira 0ee1d284. 0 or unset = no cap. "
                             "Cache keys include the cap so switching values "
                             "does not corrupt cached tokens.")
    parser.add_argument("--log-path-only-cap", type=int, default=None,
                        help="Setup A (Ch4 sec.4.7.1 causal isolation): cap "
                             "events ONLY on the dominant path per PID, when "
                             "that path's event share exceeds the threshold. "
                             "Other paths in the same PID stay uncapped, so "
                             "encryption-signature events are preserved while "
                             "log-spam is suppressed.  Mutually exclusive "
                             "with --per-path-cap.  0 or unset = disabled. "
                             "Cache key uses __logcapN__shareTT suffix.")
    parser.add_argument("--log-path-share-threshold", type=float, default=None,
                        help="Top-path event-share threshold above which "
                             "Setup A activates for a PID (default 0.80, "
                             "matching the Setup D 'log-only writer' "
                             "definition in memory/akira_fn_root_cause_setup_d.md).")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Per-file tokenised tensor cache (built by "
                             "pretokenize.py on CPU to skip ~20min/fold load)")
    parser.add_argument("--war-clear", action="store_true",
                        help="Use CLEAR-faithful WaR/RaR.  REQUIRES the input "
                             "parquet dataset to have pre-computed WaR_clear "
                             "and RaR_clear columns (built by "
                             "Data_preproc/precompute_war_rar_clear.py).  "
                             "Tokenizer cache uses __warclear suffix so "
                             "legacy and clear caches coexist.  WARNING: "
                             "ckpt files are NOT WaR-tagged -- do not resume "
                             "a legacy-WaR run with --war-clear (silent "
                             "semantic mix).  Use a fresh --out dir.")
    parser.add_argument("--num-layers", type=int, default=None,
                        help="Override LSTM num_layers (default 1 per "
                             "hyperparam freeze).  Used by layer-ablation "
                             "notebook to sweep {1, 2, 3}.  Checkpoints save "
                             "num_layers in config so model_loader can "
                             "reconstruct correctly.")
    parser.add_argument("--hidden-size", type=int, default=None,
                        help="Override LSTM hidden_size (default 64).  Used "
                             "by hidden-dim ablation to sweep {32, 64, 128}.")
    parser.add_argument("--suffix", type=str, default=None,
                        help="Required filename suffix for malware parquets "
                             "(default '_filtered' for v478).  Pass empty "
                             "string to use plain recording.parquet on v290 "
                             "datasets that were never preprocess-filtered.")
    parser.add_argument("--no-stateful", action="store_true",
                        help="Ablation (Ch4 sec.4.4 'Without stateful hidden "
                             "state'): reset LSTM hidden to zeros at the "
                             "start of EVERY chunk during train + eval, so "
                             "the model cannot carry pre-encryption context "
                             "across chunks within a process.  Tokenizer "
                             "output and per-process gradient accumulation "
                             "are unchanged.  WARNING: do NOT resume a "
                             "baseline (stateful) ckpt with --no-stateful "
                             "(silent train/eval mismatch).  Use a fresh "
                             "--out dir.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{args.family}.json"
    if args.resume and result_path.exists() and _is_valid_result(result_path):
        print(f"[SKIP] {result_path} already present + schema-valid")
        return

    cfg = Config(
        seed=args.seed,
        war_clear=bool(args.war_clear),
        stateful_hidden=not bool(args.no_stateful),
    )
    if args.suffix is not None:
        cfg.required_suffix = args.suffix
    if args.benign_pool_size is not None:
        cfg.benign_pool_size = int(args.benign_pool_size)
    if args.per_path_cap is not None:
        cfg.per_path_event_cap = int(args.per_path_cap)
    if args.log_path_only_cap is not None:
        cfg.log_path_only_cap = int(args.log_path_only_cap)
    if args.log_path_share_threshold is not None:
        cfg.log_path_share_threshold = float(args.log_path_share_threshold)
    if args.num_layers is not None:
        cfg.num_layers = int(args.num_layers)
    if args.hidden_size is not None:
        cfg.hidden_size = int(args.hidden_size)
    if args.pos_weight_max is not None:
        cfg.pos_weight_max = float(args.pos_weight_max)

    # Sanity warning: --war-clear with existing legacy ckpt = silent corruption
    if args.war_clear:
        ckpt_path = out_dir / "ckpt" / f"{args.family}_latest.pth"
        if ckpt_path.exists():
            print(f"  [WARN] --war-clear=True but ckpt {ckpt_path.name} exists. "
                  f"If trained with legacy WaR, resume will mix semantics. "
                  f"Use a fresh --out dir if uncertain.")
    # Sanity warning: --no-stateful with existing baseline ckpt = silent mismatch
    if args.no_stateful:
        ckpt_path = out_dir / "ckpt" / f"{args.family}_latest.pth"
        if ckpt_path.exists():
            print(f"  [WARN] --no-stateful=True but ckpt {ckpt_path.name} exists. "
                  f"If trained with stateful=True, resume will mix train/eval "
                  f"semantics.  Use a fresh --out dir if uncertain.")
    # Sanity warning: --log-path-only-cap with existing baseline ckpt = silent mix
    if args.log_path_only_cap is not None and args.log_path_only_cap > 0:
        ckpt_path = out_dir / "ckpt" / f"{args.family}_latest.pth"
        if ckpt_path.exists():
            print(f"  [WARN] --log-path-only-cap={args.log_path_only_cap} but "
                  f"ckpt {ckpt_path.name} exists. If trained without Setup A, "
                  f"resume will mix tokenisation semantics.  Use a fresh --out "
                  f"dir if uncertain.")
    run_lofo_fold(
        family=args.family,
        cfg=cfg,
        data_root=args.data_root,
        out_dir=out_dir,
        epochs_override=args.epochs,
        max_benign_override=args.max_benign,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
