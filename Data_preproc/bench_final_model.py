"""Benchmark inference latency + sample-demo for clear_ulstm_merged_final.pth.

Outputs:
- results/bench/latency.json
- results/bench/sample_inference_demo.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ML_Pipeline" / "training"))
sys.path.insert(0, str(ROOT / "inference"))

from lofo_pipeline import Config  # noqa: E402
from model_loader import Clear_uLSTM  # noqa: E402

CKPT = ROOT / "models" / "clear_ulstm_merged_final.pth"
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
    )
    model = Clear_uLSTM(cfg.vocab_size, cfg.embed_dim, cfg.hidden_size)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] params={n_params:,}  best_val_loss={state['best_val_loss']:.4f}")
    return model, cfg


def bench_latency(model, cfg, n_warmup=20, n_iter=500):
    """Measure ms per chunk on CPU. Chunk = 200 tokens (100 events × 2)."""
    model.eval()
    chunk_size_tokens = cfg.chunk_size * 2

    rng = np.random.default_rng(42)
    tokens = torch.tensor(rng.integers(0, cfg.vocab_size, (1, chunk_size_tokens)),
                          dtype=torch.long)
    hidden = None

    # warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _, hidden = model(tokens, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())

    # timed
    times_ms = []
    with torch.no_grad():
        for _ in range(n_iter):
            t0 = time.perf_counter()
            _, hidden = model(tokens, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

    arr = np.array(times_ms)
    result = {
        "chunk_tokens": chunk_size_tokens,
        "events_per_chunk": cfg.chunk_size,
        "n_iter": n_iter,
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "throughput_chunks_per_sec": float(1000.0 / arr.mean()),
        "throughput_events_per_sec": float(cfg.chunk_size * 1000.0 / arr.mean()),
        "device": "cpu",
    }
    return result


def main():
    print("="*60)
    print("INFERENCE LATENCY BENCHMARK — clear_ulstm_merged_final")
    print("="*60)
    model, cfg = load_model()

    print("\n[bench] running 500 iterations on CPU...")
    lat = bench_latency(model, cfg, n_warmup=20, n_iter=500)

    print(f"\n=== Results (1 chunk = {cfg.chunk_size} events = "
          f"{cfg.chunk_size*2} tokens) ===")
    print(f"Mean latency      : {lat['mean_ms']:.3f} ms/chunk")
    print(f"Median latency    : {lat['median_ms']:.3f} ms/chunk")
    print(f"P95 latency       : {lat['p95_ms']:.3f} ms/chunk")
    print(f"P99 latency       : {lat['p99_ms']:.3f} ms/chunk")
    print(f"Throughput        : {lat['throughput_chunks_per_sec']:.0f} chunks/sec")
    print(f"                  : {lat['throughput_events_per_sec']:,.0f} events/sec")

    out = OUT_DIR / "latency.json"
    out.write_text(json.dumps(lat, indent=2))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
