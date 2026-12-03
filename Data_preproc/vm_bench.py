"""Standalone latency benchmark for the VM (no project imports).

Inlines Clear_uLSTM definition and hardcodes the frozen hyperparameters
(vocab=1024, embed=128, hidden=64, chunk_size=100) so the only Python
dependencies are torch + numpy. This avoids pulling sklearn/pandas/tqdm
onto the VM just for a latency measurement.

Run on VM:
    ~/bench/.venv/bin/python ~/bench/vm_bench.py

Output:
    ~/bench/latency_vm.json  (same schema as results/bench/latency.json)
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "clear_ulstm_merged_final.pth"
OUT_PATH = HERE / "latency_vm.json"


class Clear_uLSTM(nn.Module):
    """Match inference/model_loader.py:Clear_uLSTM exactly."""

    def __init__(self, vocab_size=1024, embed_dim=128, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        last = self.dropout(out[:, -1, :])
        logits = self.fc2(torch.relu(self.fc1(last))).squeeze(-1)
        return logits, hidden


def load_model() -> tuple[Clear_uLSTM, dict]:
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    model = Clear_uLSTM(
        vocab_size=cfg.get("vocab_size", 1024),
        embed_dim=cfg.get("embed_dim", 128),
        hidden_size=cfg.get("hidden_size", 64),
    )
    ckpt_state = state.get("model_state", state.get("model_state_dict", state))
    ckpt_state = {k.replace("_orig_mod.", ""): v for k, v in ckpt_state.items()}
    model.load_state_dict(ckpt_state, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] params={n_params:,}  best_val_loss={state.get('best_val_loss', 0.0):.4f}")
    return model, cfg


def bench(model, cfg, n_warmup=20, n_iter=500):
    chunk_size = cfg.get("chunk_size", 100)
    chunk_tokens = chunk_size * 2

    rng = np.random.default_rng(42)
    tokens = torch.tensor(
        rng.integers(0, cfg.get("vocab_size", 1024), (1, chunk_tokens)),
        dtype=torch.long,
    )
    hidden = None

    with torch.no_grad():
        for _ in range(n_warmup):
            _, hidden = model(tokens, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())

    times_ms = []
    with torch.no_grad():
        for _ in range(n_iter):
            t0 = time.perf_counter()
            _, hidden = model(tokens, hidden)
            hidden = (hidden[0].detach(), hidden[1].detach())
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

    arr = np.array(times_ms)
    return {
        "chunk_tokens": chunk_tokens,
        "events_per_chunk": chunk_size,
        "n_iter": n_iter,
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "throughput_chunks_per_sec": float(1000.0 / arr.mean()),
        "throughput_events_per_sec": float(chunk_size * 1000.0 / arr.mean()),
        "device": "cpu",
        "host": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
    }


def main():
    print("=" * 60)
    print("VM INFERENCE LATENCY BENCHMARK")
    print("=" * 60)
    print(f"[env] host={platform.node()} os={platform.platform()}")
    print(f"[env] python={sys.version.split()[0]} torch={torch.__version__}")
    print(f"[env] cpu_threads={torch.get_num_threads()}")

    model, cfg = load_model()

    print("\n[bench] warmup=20  iter=500  device=cpu")
    out = bench(model, cfg)

    print("\n=== Results (1 chunk = 100 events = 200 tokens) ===")
    print(f"Mean   : {out['mean_ms']:.3f} ms/chunk")
    print(f"Median : {out['median_ms']:.3f} ms/chunk")
    print(f"P95    : {out['p95_ms']:.3f} ms/chunk")
    print(f"P99    : {out['p99_ms']:.3f} ms/chunk")
    print(f"Throughput: {out['throughput_events_per_sec']:,.0f} events/sec")

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {OUT_PATH}")


if __name__ == "__main__":
    main()
