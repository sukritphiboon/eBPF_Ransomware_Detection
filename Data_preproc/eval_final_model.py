"""Evaluate clear_ulstm_merged_final on reconstructed test split.

Outputs:
  results/bench/test_predictions.json   per-process probs + labels
  results/bench/test_metrics.json       MDR/AUC/F1/Precision/Recall
  results/bench/mbd3_per_process.json   bytes-to-detection per malware proc
  results/bench/roc_curve.png
  results/bench/confusion_matrix.png
  results/bench/sample_inference_demo.json   single-malware streaming trace
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))
sys.path.insert(0, str(ROOT / "inference"))

from lofo_pipeline import Config, build_final_split, discover_files  # noqa: E402
from model_loader import Clear_uLSTM  # noqa: E402
from batch_tokenizer import tokenize_parquet  # noqa: E402

CKPT = ROOT / "models" / "clear_ulstm_merged_final.pth"
DATA_ROOT = ROOT / "dataset_final_for_ai"
OUT_DIR = ROOT / "results" / "bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_model() -> tuple[Clear_uLSTM, Config]:
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg_dict = state.get("config", {})
    cfg = Config(
        vocab_size=cfg_dict.get("vocab_size", 1024),
        embed_dim=cfg_dict.get("embed_dim", 128),
        hidden_size=cfg_dict.get("hidden_size", 64),
        chunk_size=cfg_dict.get("chunk_size", 100),
        decision_threshold=cfg_dict.get("decision_threshold", 0.30),
        seed=cfg_dict.get("seed", 42),
    )
    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model, cfg


def stream_inference_with_mbd3(model, cfg, tokens_np, sizes_np, opcodes_np):
    """Run streaming inference; return (max_prob, mbd3_bytes_at_first_detection,
    chunk_probs, chunk_cum_write_bytes)."""
    chunk_tokens = cfg.chunk_size * 2
    n_events = len(opcodes_np)
    bytes_to_detection = None
    chunk_probs = []
    chunk_cum_write = []

    cum_write = 0
    max_prob = 0.0
    hidden = None

    tokens_t = torch.tensor(tokens_np, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        n_chunks = max(1, (tokens_t.shape[1] + chunk_tokens - 1) // chunk_tokens)
        for ci in range(n_chunks):
            start_tok = ci * chunk_tokens
            end_tok = min(start_tok + chunk_tokens, tokens_t.shape[1])
            chunk = tokens_t[:, start_tok:end_tok]
            if chunk.shape[1] == 0:
                break
            logits, hidden = model(chunk, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            p = torch.sigmoid(logits).item()

            # event indices for this chunk (chunk_tokens = 2 tokens/event)
            ev_start = (start_tok // 2)
            ev_end = (end_tok // 2)
            # WRITE opcode = 1
            mask = opcodes_np[ev_start:ev_end] == 1
            cum_write += int(sizes_np[ev_start:ev_end][mask].sum())

            chunk_probs.append(p)
            chunk_cum_write.append(cum_write)

            if p > max_prob:
                max_prob = p
            if bytes_to_detection is None and p >= cfg.decision_threshold:
                bytes_to_detection = cum_write

    return max_prob, bytes_to_detection, chunk_probs, chunk_cum_write


def tokenize_with_aux(parquet_path):
    """Read parquet, tokenize per PID, also return sizes + opcodes."""
    df = pd.read_parquet(parquet_path)
    if "Label" not in df.columns:
        return {}
    per_pid = tokenize_parquet(df)  # {pid: (tokens, sizes, opcodes, label)}
    return per_pid


def main():
    print("="*60)
    print("EVALUATING clear_ulstm_merged_final ON TEST SPLIT")
    print("="*60)
    model, cfg = load_model()
    print(f"[MODEL] params={sum(p.numel() for p in model.parameters()):,} "
          f"τ={cfg.decision_threshold}")

    # ---- 1. Reconstruct test split ----
    print("\n[split] discovering files...")
    all_files = discover_files(str(DATA_ROOT), cfg)
    train_files, val_files, test_files = build_final_split(all_files, cfg)
    print(f"[split] train={len(train_files)} val={len(val_files)} "
          f"test={len(test_files)}")

    # ---- 2. Run streaming inference on test set ----
    all_probs = []
    all_labels = []
    all_meta = []
    mbd3_records = []  # malware-only

    t0 = time.perf_counter()
    for fi, fp in enumerate(test_files):
        if fi % 5 == 0:
            print(f"  [{fi+1}/{len(test_files)}] {Path(fp).parent.name}/{Path(fp).name[:30]}")
        per_pid = tokenize_with_aux(fp)
        for pid, payload in per_pid.items():
            tokens, sizes, opcodes, label = payload
            if len(tokens) == 0:
                continue
            max_prob, btd, _, _ = stream_inference_with_mbd3(
                model, cfg, np.asarray(tokens), np.asarray(sizes),
                np.asarray(opcodes)
            )
            all_probs.append(max_prob)
            all_labels.append(int(label))
            all_meta.append({"file": Path(fp).name, "parent": Path(fp).parent.name,
                              "pid": int(pid), "n_events": len(tokens)//2})
            if label == 1:
                mbd3_records.append({
                    "file": Path(fp).name, "parent": Path(fp).parent.name,
                    "pid": int(pid),
                    "max_prob": float(max_prob),
                    "detected": bool(max_prob >= cfg.decision_threshold),
                    "bytes_to_detection": int(btd) if btd is not None else None,
                    "kb_to_detection": (btd / 1024) if btd is not None else None,
                })
    elapsed = time.perf_counter() - t0
    print(f"[inference] processed {len(all_probs)} procs in {elapsed:.1f}s")

    # ---- 3. Save predictions ----
    pred_path = OUT_DIR / "test_predictions.json"
    pred_path.write_text(json.dumps({
        "n_procs": len(all_probs),
        "labels": all_labels,
        "probs": all_probs,
        "meta": all_meta,
    }, indent=2))
    print(f"[saved] {pred_path}")

    # ---- 4. Compute metrics ----
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    preds = (probs >= cfg.decision_threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    n_mw = tp + fn
    n_bn = fp + tn
    recall = tp / max(1, n_mw)
    precision = tp / max(1, tp + fp)
    f1 = 2 * recall * precision / max(1e-9, recall + precision)
    mdr = fn / max(1, n_mw) * 100

    # AUC via sklearn
    try:
        from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
        auc = float(roc_auc_score(labels, probs)) if n_mw > 0 and n_bn > 0 else None
    except ImportError:
        auc = None

    metrics = {
        "n_procs": len(all_probs),
        "n_malware": n_mw, "n_benign": n_bn,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "MDR_pct": float(mdr),
        "Recall": float(recall),
        "Precision": float(precision),
        "F1": float(f1),
        "AUC": float(auc) if auc is not None else None,
        "threshold": cfg.decision_threshold,
    }
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n=== TEST SET METRICS ===")
    print(json.dumps(metrics, indent=2))

    # ---- 5. MBD3 per process ----
    (OUT_DIR / "mbd3_per_process.json").write_text(json.dumps(mbd3_records, indent=2))
    detected = [r for r in mbd3_records if r["detected"]]
    if detected:
        kb_list = [r["kb_to_detection"] for r in detected if r["kb_to_detection"] is not None]
        if kb_list:
            print(f"\n=== MBD3 (malware procs detected, n={len(kb_list)}) ===")
            print(f"  Median: {np.median(kb_list):.2f} KB")
            print(f"  P75:    {np.percentile(kb_list, 75):.2f} KB")
            print(f"  P90:    {np.percentile(kb_list, 90):.2f} KB")
            print(f"  Min:    {np.min(kb_list):.2f} KB")
            print(f"  Max:    {np.max(kb_list):.2f} KB")

    # ---- 6. Plots ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # ROC curve
        if auc is not None:
            fpr, tpr, _ = roc_curve(labels, probs)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, color="#1f77b4", lw=2,
                     label=f"AUC = {auc:.4f}")
            ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.5)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC — Test set (n={len(labels)} procs)")
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT_DIR / "roc_curve.png", dpi=150)
            plt.close(fig)
            print(f"[saved] {OUT_DIR/'roc_curve.png'}")

        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benign", "Malware"])
        ax.set_yticklabels(["Benign", "Malware"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — Test (τ={cfg.decision_threshold})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max()/2 else "black",
                         fontsize=14, fontweight="bold")
        plt.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
        plt.close(fig)
        print(f"[saved] {OUT_DIR/'confusion_matrix.png'}")
    except Exception as e:
        print(f"[warn] plot failed: {e}")

    # ---- 7. Sample inference demo (one malware) ----
    print("\n=== SAMPLE INFERENCE DEMO ===")
    if mbd3_records:
        # pick first malware that was detected with shortest btd
        det_sorted = sorted(
            [r for r in mbd3_records if r["detected"] and r.get("kb_to_detection")],
            key=lambda r: r["kb_to_detection"]
        )
        if det_sorted:
            sample = det_sorted[0]
            sample_path = DATA_ROOT / sample["parent"] / sample["file"]
            if sample_path.exists():
                per_pid = tokenize_with_aux(sample_path)
                payload = per_pid.get(sample["pid"])
                if payload:
                    tokens, sizes, opcodes, label = payload
                    _, btd, chunk_probs, cum_write = stream_inference_with_mbd3(
                        model, cfg, np.asarray(tokens), np.asarray(sizes),
                        np.asarray(opcodes))
                    demo = {
                        "sample_file": sample["file"],
                        "sample_family": sample["parent"],
                        "sample_pid": sample["pid"],
                        "n_chunks": len(chunk_probs),
                        "max_prob": float(max(chunk_probs)),
                        "first_detection_chunk": next(
                            (i for i, p in enumerate(chunk_probs)
                             if p >= cfg.decision_threshold), None),
                        "bytes_to_detection": btd,
                        "kb_to_detection": btd/1024 if btd else None,
                        "chunk_probs_first_20": chunk_probs[:20],
                        "cum_write_kb_first_20": [b/1024 for b in cum_write[:20]],
                    }
                    (OUT_DIR / "sample_inference_demo.json").write_text(
                        json.dumps(demo, indent=2))
                    print(f"  Family: {sample['parent']}")
                    print(f"  PID: {sample['pid']}")
                    print(f"  First detection at chunk: {demo['first_detection_chunk']}")
                    print(f"  Bytes-to-detection: {demo['kb_to_detection']:.2f} KB")
                    print(f"  Total chunks: {demo['n_chunks']}")
                    print(f"[saved] {OUT_DIR/'sample_inference_demo.json'}")

    print("\n" + "="*60)
    print("DONE.")


if __name__ == "__main__":
    main()
