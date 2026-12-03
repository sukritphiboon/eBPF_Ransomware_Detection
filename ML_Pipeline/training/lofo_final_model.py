"""CLI: train production model on all 14 families + FP regression gate.

Example:
    python ML_Pipeline/training/lofo_final_model.py \
        --data-root dataset_final_for_ai \
        --out models/clear_ulstm_v478_final.pth \
        --baseline models/.baseline_fp.json \
        --regression results/benign_regression.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INFERENCE = ROOT / "inference"
for p in (str(HERE), str(INFERENCE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from batch_tokenizer import tokenize_parquet      # noqa: E402
from lofo_pipeline import Config, train_final_model  # noqa: E402
from model_loader import Clear_uLSTM               # noqa: E402


def _run_fp_check(ckpt_path: Path, parquet_path: Path, cfg: Config) -> float:
    """Return FP rate: fraction of benign processes alerted at threshold."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()

    df = pd.read_parquet(parquet_path)
    df = df[df["Label"] == 0]
    if len(df) == 0:
        raise RuntimeError(f"No benign rows in {parquet_path}")

    per_pid = tokenize_parquet(df)
    n_fp = 0
    n_total = 0
    with torch.no_grad():
        for pid, (tokens, _sz, _op, label) in per_pid.items():
            if label != 0:
                continue
            n_total += 1
            tokens_t = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
            hidden = None
            max_prob = 0.0
            for start in range(0, tokens_t.shape[1], cfg.chunk_size * 2):
                chunk = tokens_t[:, start:start + cfg.chunk_size * 2]
                if chunk.shape[1] == 0:
                    break
                logits, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
                p = torch.sigmoid(logits).item()
                if p > max_prob:
                    max_prob = p
            if max_prob >= cfg.decision_threshold:
                n_fp += 1
    if n_total == 0:
        return 0.0
    return n_fp / n_total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True,
                        help="Output path: models/clear_ulstm_v478_final.pth")
    parser.add_argument("--baseline", default=None,
                        help="Path to .baseline_fp.json (FP rate threshold)")
    parser.add_argument("--regression", default=None,
                        help="Benign regression parquet (required if --baseline set)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Per-file tokenised tensor cache")
    parser.add_argument("--war-clear", action="store_true",
                        help="Use CLEAR-faithful WaR/RaR.  REQUIRES input "
                             "parquet to have WaR_clear/RaR_clear columns "
                             "(built by precompute_war_rar_clear.py).  "
                             "Cache namespace separated via __warclear suffix.")
    args = parser.parse_args()

    cfg = Config(seed=args.seed, war_clear=bool(args.war_clear))
    out_path = Path(args.out)
    ckpt_path = train_final_model(cfg, args.data_root, out_path,
                                  cache_dir=args.cache_dir)

    if args.baseline is None:
        print("[INFO] no --baseline supplied; skipping FP regression gate")
        print("[OK] final model trained (not gated)")
        return

    baseline_path = Path(args.baseline)
    if args.regression is None:
        print("[ERR] --baseline requires --regression (benign parquet)")
        sys.exit(1)
    regression_path = Path(args.regression)
    if not regression_path.exists():
        print(f"[ERR] regression parquet missing: {regression_path}")
        sys.exit(1)

    fp_rate = _run_fp_check(ckpt_path, regression_path, cfg)
    print(f"[FP] measured rate on {regression_path.name}: {fp_rate*100:.3f}%")

    if not baseline_path.exists():
        print(f"[INFO] no prior baseline; writing first-run baseline -> {baseline_path}")
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        with open(baseline_path, "w", encoding="utf-8") as fh:
            json.dump({"fp_rate": fp_rate}, fh, indent=2)
        print("[OK] first-run baseline recorded; production-ready")
        return

    with open(baseline_path, "r", encoding="utf-8") as fh:
        baseline = json.load(fh)
    prior = float(baseline["fp_rate"])
    print(f"[FP] prior baseline: {prior*100:.3f}%")
    if fp_rate > prior + 1e-6:
        print(
            f"[FAIL] FP rate regressed: {fp_rate*100:.3f}% > "
            f"{prior*100:.3f}% (not production-ready)"
        )
        sys.exit(2)
    with open(baseline_path, "w", encoding="utf-8") as fh:
        json.dump({"fp_rate": fp_rate}, fh, indent=2)
    print("[OK] FP regression gate passed; production-ready")


if __name__ == "__main__":
    main()
