"""Extended evaluation tests on clear_ulstm_merged_final.

Tests run:
  Test 2  — Stage 2 heuristic on 788 FPs from test split
  Test 5  — Memory footprint during streaming inference
  Test 6  — Bootstrap CI for AUC and MDR (95%)
  Test 10 — Final model on SougoLock parquets (live test)

Outputs land in results/bench/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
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

# ---- TRUSTED_PROCESSES (post-patch) ----
TRUSTED_PROCESSES = {
    "dpkg", "dpkg-deb", "apt", "aptd", "apt-get", "apt-cache",
    "snap", "snapd", "packagekitd", "gpgv", "gpg",
    "rsyslogd", "journald", "systemd-journal", "journalctl",
    "depmod", "update-initramfs", "dkms",
    "unattended-upgr", "update-manager",
    "cron", "anacron", "logrotate",
    "firefox", "chrome", "thunderbird",
    "gnome-software", "software-center",
    "cp", "mv", "rsync", "tar", "gzip", "bzip2", "xz",
    "cat", "head", "tail", "less", "more", "grep", "find",
    "man", "info", "python3", "python", "pip", "node", "npm",
    "xdg-document-po", "xdg-desktop-por", "tracker-miner-f",
    "git", "git-remote-http", "soffice.bin",
    "7z", "as", "ld", "cc1", "xdelta3",
    "avahi-daemon", "dbus-daemon", "accounts-daemon",
    "fuse mainloop", "rs:main q:reg",
    "gmain", "apt.systemd.dai",
}
SYSTEM_PATHS = ("/var/", "/usr/", "/lib/", "/lib64/", "/etc/", "/boot/",
                "/snap/", "/proc/", "/sys/", "/run/", "/tmp/", "/dev/")
USER_DATA_PATHS = ("/home/", "/media/", "/mnt/", "/opt/", "/srv/", "/root/")
RANSOM_EXT = {".encrypted", ".locked", ".crypt", ".enc", ".ransom",
              ".sougolock", ".monti", ".tmp_", ".vemar"}


def stage2_simulate(comm, prob, paths_written, write_bytes):
    score = prob
    cl = (comm or "").lower().strip()
    if cl in TRUSTED_PROCESSES:
        score -= 0.3
    if paths_written:
        u = sum(1 for p in paths_written if p.startswith(USER_DATA_PATHS))
        s = sum(1 for p in paths_written if p.startswith(SYSTEM_PATHS))
        if u / len(paths_written) > 0.8:
            score += 0.1
        elif s > 0 and u == 0:
            score -= 0.3
    if paths_written:
        n_re = sum(1 for p in paths_written
                   if os.path.splitext(p)[1].lower() in RANSOM_EXT)
        if n_re > 0:
            score += 0.2
    if paths_written and len(paths_written) >= 10:
        exts = {os.path.splitext(p)[1].lower() for p in paths_written
                if os.path.splitext(p)[1]}
        if len(exts) / len(paths_written) > 0.3:
            score += 0.05
    if write_bytes > 10 * 1024 * 1024 and len(paths_written) > 50:
        score += 0.05
    return score >= 0.85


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


# ════════════════════════════════════════════════════════════════════════════
def test2_stage2_on_test_fps(model, cfg):
    """Apply Stage 2 heuristic on 788 FPs from test_predictions.json."""
    print("\n" + "=" * 60)
    print("TEST 2 — Stage 2 heuristic on test split FPs")
    print("=" * 60)

    pred_path = OUT_DIR / "test_predictions.json"
    if not pred_path.exists():
        print(f"[SKIP] {pred_path} not found — run eval_final_model.py first")
        return

    pred = json.loads(pred_path.read_text())
    labels = pred["labels"]
    probs = pred["probs"]
    meta = pred["meta"]

    fp_indices = [i for i in range(len(labels))
                  if labels[i] == 0 and probs[i] >= cfg.decision_threshold]
    print(f"[FP] {len(fp_indices)} false positives at Stage 1 (τ={cfg.decision_threshold})")

    # Group by parquet to load once each
    fps_by_file = defaultdict(list)
    for idx in fp_indices:
        fps_by_file[(meta[idx]["parent"], meta[idx]["file"])].append(
            (idx, meta[idx]["pid"], probs[idx])
        )

    n_suppressed = 0
    n_alert = 0
    suppressed_comms = defaultdict(int)
    alert_comms = defaultdict(int)

    for (parent, fname), fps in fps_by_file.items():
        candidates = [
            DATA_ROOT / "Benign_Only" / fname,
            DATA_ROOT / parent / fname,
        ]
        # also try recursive search
        if not any(c.exists() for c in candidates):
            import glob
            matches = glob.glob(str(DATA_ROOT / "**" / parent / fname),
                                recursive=True)
            if matches:
                candidates.append(Path(matches[0]))
        fpath = next((c for c in candidates if c.exists()), None)
        if fpath is None:
            continue

        df = pd.read_parquet(fpath, columns=["Process ID", "Process Name",
                                              "OpCode", "Path Name",
                                              "Size (Bytes)"])
        for idx, pid, prob in fps:
            pdf = df[df["Process ID"] == pid]
            if len(pdf) == 0:
                continue
            comm = pdf["Process Name"].iloc[0]
            wpdf = pdf[pdf["OpCode"] == 1]
            paths = set(wpdf["Path Name"].dropna().tolist())
            wb = int(wpdf["Size (Bytes)"].sum())
            alert = stage2_simulate(comm, prob, paths, wb)
            if alert:
                n_alert += 1
                alert_comms[comm] += 1
            else:
                n_suppressed += 1
                suppressed_comms[comm] += 1

    total = n_suppressed + n_alert
    if total == 0:
        print("[WARN] no FPs measurable")
        return

    print(f"\n=== Stage 2 result ===")
    print(f"  Total measurable FPs:     {total}")
    print(f"  Suppressed by Stage 2:    {n_suppressed} ({100*n_suppressed/total:.1f}%)")
    print(f"  Still alerting:           {n_alert} ({100*n_alert/total:.1f}%)")
    print(f"\n  Stage 1 FP rate:  {100*total/71067:.3f}%  (788/71067)")
    print(f"  Stage 2 FP rate:  {100*n_alert/71067:.3f}%  ({n_alert}/71067)")
    if n_alert > 0:
        print(f"  Reduction factor: {total/n_alert:.1f}×")
    else:
        print(f"  Reduction factor: ∞ (zero remaining alerts)")

    print(f"\n  Top still-alerting comms:")
    for c, n in sorted(alert_comms.items(), key=lambda x: -x[1])[:10]:
        print(f"    {c:<24} {n}")

    out = {
        "stage1_fps": total,
        "stage1_fp_rate_pct": round(100*total/71067, 3),
        "stage2_suppressed": n_suppressed,
        "stage2_alert": n_alert,
        "stage2_fp_rate_pct": round(100*n_alert/71067, 3),
        "reduction_factor": round(total/n_alert, 1) if n_alert > 0 else None,
        "still_alerting_comms": dict(alert_comms),
        "suppressed_comms_top": dict(sorted(suppressed_comms.items(),
                                            key=lambda x: -x[1])[:20]),
    }
    out_path = OUT_DIR / "test2_stage2_on_test_fps.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}")


# ════════════════════════════════════════════════════════════════════════════
def test5_memory_footprint(model, cfg):
    """Measure RSS memory while running inference on multi-process workload."""
    print("\n" + "=" * 60)
    print("TEST 5 — Memory footprint during inference")
    print("=" * 60)

    proc = psutil.Process()
    rss_baseline = proc.memory_info().rss / 1024 / 1024  # MB

    # Run inference on a large parquet (simulate sustained workload)
    import glob
    sample = next(iter(glob.glob(
        str(DATA_ROOT / "**" / "RUN_*" / "recording_filtered.parquet"),
        recursive=True)), None)
    if sample is None:
        print("[SKIP] no sample parquet found")
        return

    df = pd.read_parquet(sample)
    per_pid = tokenize_parquet(df)
    print(f"[sample] {len(per_pid)} processes from {Path(sample).parent.name}")

    chunk_tokens = cfg.chunk_size * 2
    rss_samples = []
    n_chunks_total = 0

    with torch.no_grad():
        for i, (pid, payload) in enumerate(per_pid.items()):
            tokens, _, _, _ = payload
            if len(tokens) == 0:
                continue
            tokens_t = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
            hidden = None
            for s in range(0, tokens_t.shape[1], chunk_tokens):
                chunk = tokens_t[:, s:s + chunk_tokens]
                if chunk.shape[1] == 0:
                    break
                _, hidden = model(chunk, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
                n_chunks_total += 1
                if n_chunks_total % 100 == 0:
                    rss_samples.append(proc.memory_info().rss / 1024 / 1024)

    rss_final = proc.memory_info().rss / 1024 / 1024
    rss_peak = max(rss_samples) if rss_samples else rss_final

    out = {
        "baseline_rss_mb": round(rss_baseline, 1),
        "peak_rss_mb": round(rss_peak, 1),
        "final_rss_mb": round(rss_final, 1),
        "memory_growth_mb": round(rss_final - rss_baseline, 1),
        "n_processes_processed": len(per_pid),
        "n_chunks_total": n_chunks_total,
        "model_state_size_mb": 0.7,  # ~700 KB checkpoint
        "comment": "Single-process Python; per-PID hidden state (h, c) is "
                   "2 × hidden_size × float32 = 2 × 64 × 4 = 512 B per active process",
    }
    print(f"\n=== Memory footprint ===")
    print(f"  Baseline RSS:   {out['baseline_rss_mb']} MB")
    print(f"  Peak RSS:       {out['peak_rss_mb']} MB")
    print(f"  Final RSS:      {out['final_rss_mb']} MB")
    print(f"  Growth:         {out['memory_growth_mb']} MB")
    print(f"  Per-PID state:  ~512 B (hidden + cell state, float32)")
    print(f"  Procs handled:  {out['n_processes_processed']}")
    print(f"  Chunks done:    {out['n_chunks_total']}")

    out_path = OUT_DIR / "test5_memory_footprint.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}")


# ════════════════════════════════════════════════════════════════════════════
def test6_bootstrap_ci(cfg):
    """Bootstrap 95% CI for AUC + MDR on test predictions."""
    print("\n" + "=" * 60)
    print("TEST 6 — Bootstrap CI (n=1000 resamples, 95% CI)")
    print("=" * 60)

    pred_path = OUT_DIR / "test_predictions.json"
    if not pred_path.exists():
        print(f"[SKIP] {pred_path} not found")
        return

    pred = json.loads(pred_path.read_text())
    labels = np.array(pred["labels"])
    probs = np.array(pred["probs"])
    n = len(labels)

    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    n_boot = 1000

    aucs, mdrs, recalls, precisions = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        l = labels[idx]
        p = probs[idx]
        if (l == 1).sum() == 0 or (l == 0).sum() == 0:
            continue
        try:
            aucs.append(roc_auc_score(l, p))
        except Exception:
            continue
        preds = (p >= cfg.decision_threshold).astype(int)
        tp = ((preds == 1) & (l == 1)).sum()
        fn = ((preds == 0) & (l == 1)).sum()
        fp = ((preds == 1) & (l == 0)).sum()
        n_mw = tp + fn
        if n_mw > 0:
            mdrs.append(fn / n_mw * 100)
            recalls.append(tp / n_mw)
        if tp + fp > 0:
            precisions.append(tp / (tp + fp))

    def ci(arr, name):
        a = np.array(arr)
        lo = np.percentile(a, 2.5)
        hi = np.percentile(a, 97.5)
        m = a.mean()
        return f"  {name:<10} mean={m:.4f}  95% CI [{lo:.4f}, {hi:.4f}]"

    print(f"\n=== 95% Bootstrap CI (n={len(aucs)}/{n_boot}) ===")
    print(ci(aucs, "AUC"))
    print(ci(mdrs, "MDR%"))
    print(ci(recalls, "Recall"))
    print(ci(precisions, "Precision"))

    out = {
        "n_resamples": len(aucs),
        "AUC":      {"mean": float(np.mean(aucs)),
                     "ci_lo": float(np.percentile(aucs, 2.5)),
                     "ci_hi": float(np.percentile(aucs, 97.5))},
        "MDR_pct":  {"mean": float(np.mean(mdrs)),
                     "ci_lo": float(np.percentile(mdrs, 2.5)),
                     "ci_hi": float(np.percentile(mdrs, 97.5))},
        "Recall":   {"mean": float(np.mean(recalls)),
                     "ci_lo": float(np.percentile(recalls, 2.5)),
                     "ci_hi": float(np.percentile(recalls, 97.5))},
        "Precision":{"mean": float(np.mean(precisions)),
                     "ci_lo": float(np.percentile(precisions, 2.5)),
                     "ci_hi": float(np.percentile(precisions, 97.5))},
    }
    out_path = OUT_DIR / "test6_bootstrap_ci.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}")


# ════════════════════════════════════════════════════════════════════════════
def test10_sougolock_live(model, cfg):
    """Run final model on all SougoLock parquets — confirm 100% MDR is real."""
    print("\n" + "=" * 60)
    print("TEST 10 — Final model on SougoLock parquets")
    print("=" * 60)

    sg_files = sorted((DATA_ROOT / "SougoLock").glob("RUN_*/recording_filtered.parquet"))
    print(f"[SougoLock] {len(sg_files)} parquets found")

    results = []
    chunk_tokens = cfg.chunk_size * 2
    with torch.no_grad():
        for fp in sg_files:
            df = pd.read_parquet(fp)
            per_pid = tokenize_parquet(df)
            for pid, payload in per_pid.items():
                tokens, _, _, label = payload
                if label != 1 or len(tokens) == 0:
                    continue
                tokens_t = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
                hidden = None
                max_prob = 0.0
                for s in range(0, tokens_t.shape[1], chunk_tokens):
                    chunk = tokens_t[:, s:s + chunk_tokens]
                    if chunk.shape[1] == 0:
                        break
                    logits, hidden = model(chunk, hidden)
                    hidden = (hidden[0].detach(), hidden[1].detach())
                    p = torch.sigmoid(logits).item()
                    if p > max_prob:
                        max_prob = p
                results.append({
                    "run": fp.parent.name,
                    "pid": int(pid),
                    "max_prob": float(max_prob),
                    "detected": bool(max_prob >= cfg.decision_threshold),
                })

    n_total = len(results)
    n_detected = sum(1 for r in results if r["detected"])
    n_missed = n_total - n_detected
    mdr = 100 * n_missed / max(1, n_total)
    probs_arr = np.array([r["max_prob"] for r in results])

    print(f"\n=== SougoLock final-model evaluation ===")
    print(f"  Total malware procs:     {n_total}")
    print(f"  Detected:                {n_detected}")
    print(f"  Missed:                  {n_missed}")
    print(f"  MDR:                     {mdr:.2f}%")
    print(f"  Max prob — min:          {probs_arr.min():.2e}")
    print(f"  Max prob — median:       {float(np.median(probs_arr)):.2e}")
    print(f"  Max prob — max:          {probs_arr.max():.2e}")
    print(f"  Threshold:               {cfg.decision_threshold}")
    print(f"  Gap from threshold:      ~{cfg.decision_threshold/probs_arr.max():.0f}× "
          f"(threshold / max_prob)")

    out = {
        "n_procs": n_total,
        "n_detected": n_detected,
        "n_missed": n_missed,
        "MDR_pct": round(mdr, 2),
        "prob_stats": {
            "min": float(probs_arr.min()),
            "median": float(np.median(probs_arr)),
            "max": float(probs_arr.max()),
        },
        "threshold": cfg.decision_threshold,
        "comparison_with_lofo": {
            "lofo_mdr_pct": 100.0,
            "lofo_prob_range": "1e-7 to 1.5e-6",
            "final_mdr_pct": round(mdr, 2),
            "interpretation": "Final model trained on SougoLock data — "
                              "compare with LOFO (held-out) to assess "
                              "training-set vs adversarial blind-spot",
        },
        "per_proc": results,
    }
    out_path = OUT_DIR / "test10_sougolock_final.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {out_path}")


def main():
    print("EXTENDED EVALUATION TESTS")
    model, cfg = load_model()
    print(f"[MODEL] params={sum(p.numel() for p in model.parameters()):,}")

    test2_stage2_on_test_fps(model, cfg)
    test5_memory_footprint(model, cfg)
    test6_bootstrap_ci(cfg)
    test10_sougolock_live(model, cfg)

    print("\n" + "=" * 60)
    print("DONE — all 4 tests completed.")


if __name__ == "__main__":
    main()
