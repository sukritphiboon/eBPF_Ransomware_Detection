"""Run final model on ALL 14 family parquets (production sanity check).

This is NOT a held-out evaluation — uses tokenize_parquet (label fix applied).
Final model saw 85% of these procs during training, so results are
optimistic. Use LOFO logs for unbiased per-family MDR.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))
sys.path.insert(0, str(ROOT / "inference"))

from lofo_pipeline import Config  # noqa: E402
from model_loader import Clear_uLSTM  # noqa: E402
from batch_tokenizer import tokenize_parquet  # noqa: E402

CKPT = ROOT / "models" / "clear_ulstm_merged_final.pth"
DATA_ROOT = ROOT / "dataset_final_for_ai"
OUT_DIR = ROOT / "results" / "bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_model():
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg_dict = state.get("config", {})
    cfg = Config(
        vocab_size=cfg_dict.get("vocab_size", 1024),
        embed_dim=cfg_dict.get("embed_dim", 128),
        hidden_size=cfg_dict.get("hidden_size", 64),
        chunk_size=cfg_dict.get("chunk_size", 100),
        decision_threshold=0.30,
    )
    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model, cfg


def stream_max_prob(model, cfg, tokens_np, sizes_np, opcodes_np):
    chunk_tokens = cfg.chunk_size * 2
    tokens_t = torch.tensor(tokens_np, dtype=torch.long).unsqueeze(0)
    cum_write = 0
    btd = None
    max_prob = 0.0
    hidden = None
    with torch.no_grad():
        for s in range(0, tokens_t.shape[1], chunk_tokens):
            chunk = tokens_t[:, s:s + chunk_tokens]
            if chunk.shape[1] == 0:
                break
            logits, hidden = model(chunk, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            p = torch.sigmoid(logits).item()
            ev_s = s // 2
            ev_e = (s + chunk.shape[1]) // 2
            mask = opcodes_np[ev_s:ev_e] == 1
            cum_write += int(sizes_np[ev_s:ev_e][mask].sum())
            if p > max_prob:
                max_prob = p
            if btd is None and p >= cfg.decision_threshold:
                btd = cum_write
    return max_prob, btd


def main():
    print("=" * 60)
    print("FULL EVALUATION — Final model on all 14 family parquets")
    print("=" * 60)
    print("NOTE: This is OPTIMISTIC (model saw 85% during training).")
    print("Use LOFO logs for unbiased per-family MDR.\n")

    model, cfg = load_model()

    families = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
                "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
                "Sodinokibi", "SougoLock"]

    per_family_results = {}
    print(f"{'Family':<14} {'MW procs':>9} {'Detected':>9} {'MDR%':>7} "
          f"{'AUC':>7} {'min_p':>10} {'med_p':>10} {'MBD3 KB':>10}")
    print('-' * 92)

    for fam in families:
        fam_dir = DATA_ROOT / fam
        if not fam_dir.exists():
            continue
        parquets = sorted(fam_dir.glob("RUN_*/recording_filtered.parquet"))
        if not parquets:
            continue

        mw_records = []
        bn_probs = []  # for AUC
        for pq in parquets:
            try:
                df = pd.read_parquet(pq)
                per_pid = tokenize_parquet(df)
                for pid, payload in per_pid.items():
                    tokens, sizes, opcodes, label = payload
                    if len(tokens) == 0:
                        continue
                    max_prob, btd = stream_max_prob(
                        model, cfg, tokens, sizes, opcodes)
                    if label == 1:
                        mw_records.append({
                            "pid": int(pid), "run": pq.parent.name,
                            "max_prob": float(max_prob),
                            "detected": bool(max_prob >= cfg.decision_threshold),
                            "kb_to_detection": btd/1024 if btd else None,
                        })
                    else:
                        bn_probs.append(float(max_prob))
            except Exception as e:
                print(f"  [WARN] {pq.parent.name}: {e}")

        n_mw = len(mw_records)
        n_det = sum(1 for r in mw_records if r["detected"])
        mdr = (n_mw - n_det) / max(1, n_mw) * 100
        mw_probs = np.array([r["max_prob"] for r in mw_records])

        # AUC across mw + benign
        auc = None
        if n_mw > 0 and len(bn_probs) > 0:
            try:
                from sklearn.metrics import roc_auc_score
                all_p = np.concatenate([mw_probs, np.array(bn_probs)])
                all_l = np.concatenate([np.ones(n_mw), np.zeros(len(bn_probs))])
                auc = float(roc_auc_score(all_l, all_p))
            except Exception:
                pass

        kbs = [r["kb_to_detection"] for r in mw_records
               if r["detected"] and r["kb_to_detection"] is not None]
        mbd3 = float(np.percentile(kbs, 75)) if kbs else None

        per_family_results[fam] = {
            "n_malware_procs": n_mw,
            "detected": n_det,
            "MDR_pct": round(mdr, 2),
            "AUC": round(auc, 4) if auc else None,
            "min_prob": float(mw_probs.min()) if n_mw else None,
            "median_prob": float(np.median(mw_probs)) if n_mw else None,
            "MBD3_KB_P75": round(mbd3, 1) if mbd3 else None,
            "n_benign_procs": len(bn_probs),
        }
        auc_str = f"{auc:.4f}" if auc else "  --  "
        min_p = f"{mw_probs.min():.2e}" if n_mw else "--"
        med_p = f"{np.median(mw_probs):.2e}" if n_mw else "--"
        mbd3_str = f"{mbd3:.1f}" if mbd3 else "--"
        print(f"{fam:<14} {n_mw:>9} {n_det:>9} {mdr:>6.2f} "
              f"{auc_str:>7} {min_p:>10} {med_p:>10} {mbd3_str:>10}")

    # Aggregate
    total_mw = sum(r["n_malware_procs"] for r in per_family_results.values())
    total_det = sum(r["detected"] for r in per_family_results.values())
    overall_mdr = (total_mw - total_det) / max(1, total_mw) * 100
    print('-' * 92)
    print(f"{'TOTAL':<14} {total_mw:>9} {total_det:>9} {overall_mdr:>6.2f}")

    out = {
        "checkpoint": str(CKPT),
        "threshold": cfg.decision_threshold,
        "note": "Final model evaluation on ALL parquets — production sanity check, "
                "NOT held-out. Compare with LOFO logs for unbiased per-family MDR.",
        "per_family": per_family_results,
        "overall": {
            "total_malware_procs": total_mw,
            "total_detected": total_det,
            "MDR_pct": round(overall_mdr, 2),
        }
    }
    out_path = OUT_DIR / "test_all_families_final.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
