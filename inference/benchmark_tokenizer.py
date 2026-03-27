#!/usr/bin/env python3
"""
Benchmark TRACE tokenizer + model inference latency.
Run on VM: sudo /opt/trace/venv/bin/python inference/benchmark_tokenizer.py
"""
import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizer import tokenize_event, remap_opcode

print("=" * 60)
print("TRACE Latency Benchmark")
print("=" * 60)

# ── 1. Tokenizer benchmark ──
print("\n[1] Tokenizer (tokenize_event + remap_opcode)")

# Warm up
for _ in range(5000):
    op = remap_opcode(2)
    tokenize_event(1.0, op, 8191, 4096, 0.999, 0)

N = 500000
start = time.perf_counter()
for i in range(N):
    op = remap_opcode(2 if i % 2 == 0 else 1)  # alternate READ/WRITE
    tokenize_event(float(i) / 1000, op, 8191, 4096 * (i % 100), float(i - 1) / 1000, 1 - op)
elapsed = time.perf_counter() - start

tok_us = elapsed / N * 1_000_000
print(f"  {N:,} calls in {elapsed:.3f}s")
print(f"  Per-event: {tok_us:.2f} us")
print(f"  Throughput: {N / elapsed:,.0f} events/sec")
print(f"  At 1,668 ev/s (peak ransomware): {1668 * tok_us / 1000:.3f} ms/s = {1668 * tok_us / 1_000_000 * 100:.4f}% CPU")

# ── 2. Model inference benchmark ──
print("\n[2] Model inference (PyTorch CPU forward pass)")

try:
    import torch
    from model_loader import load_model

    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_clear_ulstm.pth')
    if not os.path.exists(model_path):
        model_path = '/opt/trace/models/best_clear_ulstm.pth'

    device = torch.device('cpu')
    model, _ = load_model(model_path, device)

    # Warm up
    dummy = torch.randint(0, 1024, (1, 200))
    for _ in range(10):
        with torch.no_grad():
            model(dummy, None)

    # Benchmark different chunk sizes
    for chunk_events in [50, 100, 200]:
        chunk_tokens = chunk_events * 2
        tensor = torch.randint(0, 1024, (1, chunk_tokens))

        M = 1000
        start = time.perf_counter()
        hidden = None
        for _ in range(M):
            with torch.no_grad():
                logits, hidden = model(tensor, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
        elapsed = time.perf_counter() - start

        inf_ms = elapsed / M * 1000
        print(f"  CHUNK={chunk_events} events ({chunk_tokens} tokens): {inf_ms:.3f} ms/chunk ({M / elapsed:.0f} chunks/sec)")

    # At peak rate: how often do we infer?
    print(f"\n  At 1,668 ev/s, CHUNK=100: 1 inference every {100/1668*1000:.1f} ms")
    print(f"  Inference takes ~{inf_ms:.1f} ms → {inf_ms / (100/1668*1000) * 100:.1f}% of available time")

except Exception as e:
    print(f"  [SKIP] PyTorch not available: {e}")

# ── 3. Path reconstruction simulation ──
print("\n[3] Path reconstruction (7-level dentry decode)")

parts = [b'Set1', b'NapierOne-tiny', b'JPG-from-web-tiny', b'0082-jpg.jpg', b'Benign', b'data', b'media']

N2 = 500000
start = time.perf_counter()
for _ in range(N2):
    decoded = [p.decode('utf-8', 'replace').strip() for p in parts]
    clean = [p for p in reversed(decoded) if p and p != '/']
    path = "/".join(clean)
elapsed = time.perf_counter() - start

path_us = elapsed / N2 * 1_000_000
print(f"  {N2:,} calls in {elapsed:.3f}s")
print(f"  Per-event: {path_us:.2f} us")

# ── 4. Summary ──
print("\n" + "=" * 60)
print("SUMMARY: Per-event latency breakdown")
print("=" * 60)
print(f"  Path reconstruction:  {path_us:.2f} us")
print(f"  Tokenization:         {tok_us:.2f} us")
print(f"  Total per-event:      {path_us + tok_us:.2f} us")
print(f"")
print(f"  Model inference:      ~{inf_ms:.1f} ms per chunk (every 100 events)")
print(f"  Model per-event:      ~{inf_ms * 1000 / 100:.1f} us (amortized)")
print(f"")
total_per_event = path_us + tok_us + (inf_ms * 1000 / 100)
print(f"  TOTAL per-event:      ~{total_per_event:.1f} us")
print(f"  Max throughput:       ~{1_000_000 / total_per_event:,.0f} events/sec")
print(f"  At 1,668 ev/s:        {1668 * total_per_event / 1_000_000 * 100:.2f}% CPU (single core)")
print("=" * 60)
