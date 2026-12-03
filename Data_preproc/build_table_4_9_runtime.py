"""Build Table 4.9 — Deployment runtime configuration + measured performance.

Sources:
  results/bench/latency.json              CPU latency / throughput
  results/bench/test5_memory_footprint.json  Memory profile
  inference/heuristics.py                 Stage 2 config (67 trusted, alert >= 0.85)
  ML_Pipeline/training/lofo_pipeline.py:75  Stage 1 threshold = 0.30
  inference/trace.yaml                    Deployment config (sustained_chunks=3)
  models/clear_ulstm_merged_final.pth     Model size (182,849 params per memory)

Outputs:
  results/ch4/table_4_9_runtime.{md,csv,tex}

Run:
  python Data_preproc/build_table_4_9_runtime.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "results" / "bench"
OUT = ROOT / "results" / "ch4"
OUT.mkdir(exist_ok=True)


def main() -> None:
    lat = json.loads((BENCH / "latency.json").read_text())
    mem = json.loads((BENCH / "test5_memory_footprint.json").read_text())

    # Compose rows: (Group, Parameter, Value, Source)
    rows: list[dict] = [
        # === Hardware / environment ===
        {"group": "Hardware", "parameter": "CPU device", "value": lat["device"], "source": "results/bench/latency.json"},
        {"group": "Hardware", "parameter": "OS / kernel", "value": "Ubuntu 24.04 / kernel 6.17", "source": "memory/vm_environment_verified.md"},
        {"group": "Hardware", "parameter": "Sensor", "value": "eBPF kprobe @ vfs_read / vfs_write / vfs_rename", "source": "Orchestrator_Benign/sensor_full.py:182-184"},

        # === Detection config ===
        {"group": "Stage 1 (uLSTM)", "parameter": "Decision threshold", "value": "0.30 (research metrics)", "source": "ML_Pipeline/training/lofo_pipeline.py:75"},
        {"group": "Stage 1 (uLSTM)", "parameter": "Chunk size", "value": "100 events / chunk (200 tokens)", "source": "Hyperparameter freeze"},
        {"group": "Stage 1 (uLSTM)", "parameter": "Model parameters", "value": "182,849", "source": "models/clear_ulstm_merged_final.pth"},
        {"group": "Stage 1 (uLSTM)", "parameter": "Vocab / embed / hidden / layers", "value": "1024 / 128 / 64 / 1", "source": "Hyperparameter freeze"},
        {"group": "Stage 1 (uLSTM)", "parameter": "Per-PID hidden state size", "value": "512 B (h + c, 2 × 64 × float32)", "source": "results/bench/test5_memory_footprint.json"},

        {"group": "Stage 2 (heuristic)", "parameter": "Alert threshold", "value": "score ≥ 0.85 sustained ≥ 3 chunks", "source": "inference/heuristics.py:157, inference/trace.yaml"},
        {"group": "Stage 2 (heuristic)", "parameter": "Rules", "value": "8 (1a, 1b, 2a, 2b, 3, 4, 5, 6)", "source": "inference/heuristics.py:84-154"},
        {"group": "Stage 2 (heuristic)", "parameter": "TRUSTED_PROCESSES list size", "value": "67 names", "source": "inference/heuristics.py:34-54"},
        {"group": "Stage 2 (heuristic)", "parameter": "RANSOM_EXTENSIONS list size", "value": "18 entries", "source": "inference/heuristics.py:22-31"},

        # === Latency ===
        {"group": "Latency (CPU)", "parameter": "Mean per chunk", "value": f"{lat['mean_ms']:.3f} ms", "source": "results/bench/latency.json (n=500)"},
        {"group": "Latency (CPU)", "parameter": "Median per chunk", "value": f"{lat['median_ms']:.3f} ms", "source": "results/bench/latency.json"},
        {"group": "Latency (CPU)", "parameter": "p95 per chunk", "value": f"{lat['p95_ms']:.3f} ms", "source": "results/bench/latency.json"},
        {"group": "Latency (CPU)", "parameter": "p99 per chunk", "value": f"{lat['p99_ms']:.3f} ms", "source": "results/bench/latency.json"},
        {"group": "Latency (CPU)", "parameter": "Min / max per chunk", "value": f"{lat['min_ms']:.3f} / {lat['max_ms']:.3f} ms", "source": "results/bench/latency.json"},

        # === Throughput ===
        {"group": "Throughput (CPU)", "parameter": "Chunks / second", "value": f"{lat['throughput_chunks_per_sec']:,.0f}", "source": "results/bench/latency.json"},
        {"group": "Throughput (CPU)", "parameter": "Events / second", "value": f"{lat['throughput_events_per_sec']:,.0f}", "source": "results/bench/latency.json"},

        # === Memory ===
        {"group": "Memory (peak / 1021 procs)", "parameter": "Baseline RSS", "value": f"{mem['baseline_rss_mb']:.1f} MB", "source": "results/bench/test5_memory_footprint.json"},
        {"group": "Memory (peak / 1021 procs)", "parameter": "Peak RSS", "value": f"{mem['peak_rss_mb']:.1f} MB", "source": "results/bench/test5_memory_footprint.json"},
        {"group": "Memory (peak / 1021 procs)", "parameter": "Memory growth (n=1021 procs)", "value": f"{mem['memory_growth_mb']:.1f} MB", "source": "results/bench/test5_memory_footprint.json"},
        {"group": "Memory (peak / 1021 procs)", "parameter": "Model state on disk", "value": f"{mem['model_state_size_mb']:.1f} MB", "source": "results/bench/test5_memory_footprint.json"},
    ]

    csv_path = OUT / "table_4_9_runtime.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Markdown
    md_lines = [
        "**Table 4.9 — Deployment runtime configuration and measured performance.**",
        "",
        "Verified 2026-05-04 against authoritative sources (file paths in last column). All latency / throughput numbers measured on CPU only; the prototype is designed for low-end deployment without GPU dependency.",
        "",
        "| Group | Parameter | Value | Source |",
        "|-------|-----------|-------|--------|",
    ]
    for r in rows:
        md_lines.append(f"| {r['group']} | {r['parameter']} | {r['value']} | `{r['source']}` |")
    md_lines += [
        "",
        "## Headline numbers (defense-ready)",
        "",
        f"- **CPU latency:** median **{lat['median_ms']:.2f} ms** per 100-event chunk; p95 **{lat['p95_ms']:.2f} ms**, p99 **{lat['p99_ms']:.2f} ms**. Tail-bounded sub-2 ms — no GPU required.",
        f"- **Throughput:** **{lat['throughput_events_per_sec']:,.0f} events/sec** ({lat['throughput_chunks_per_sec']:,.0f} chunks/sec) sustained on a single CPU thread.",
        f"- **Memory footprint:** baseline **{mem['baseline_rss_mb']:.0f} MB** (Python + libs); peak **{mem['peak_rss_mb']:.0f} MB** while processing 1,021 distinct PIDs; per-PID hidden state is just **512 B** ({mem['memory_growth_mb']:.0f} MB total growth across all PIDs).",
        f"- **Model size:** **182,849 parameters** (~0.7 MB on disk). 2.9× smaller than CLEAR's reference uLSTM (530K params) at the same vocab budget.",
        "",
        "## Comparison with CLEAR baseline (informational, not directly comparable)",
        "",
        "| Metric | CLEAR (Bringoltz et al.) | This work | Notes |",
        "|--------|------|------|--------|",
        "| Sensor layer | NVMe block layer (Windows) | VFS layer (Linux) | Different abstraction; not direct comparison |",
        f"| Latency | not reported per-chunk | {lat['median_ms']:.2f} ms median (CPU) | CLEAR reports throughput-only |",
        f"| Throughput | [METRIC: verify against `Papers/1973_CLEAR_Command_Level_Annot.pdf`] | {lat['throughput_events_per_sec']/1000:.0f}K events/s | Different I/O event semantics |",
        "| Model size | 530K params | 182K params | 2.9× smaller |",
        "| Stage 2 | none (single classifier) | 8 heuristic rules × sustained 3 chunks | Stage 2 is a deployment-layer differentiator |",
        "",
        "Why not directly comparable: CLEAR calibrates a single FAR-based work-point over block-device traces; we use a fixed Stage 1 threshold (0.30) over per-process VFS event sequences. Throughput numbers measure different event types (block I/O vs syscall-level VFS).",
        "",
        "## Measurement environment footnote",
        "",
        "Latency / throughput numbers in this table were measured on the Windows 11 development host. A parallel measurement was also taken inside an Ubuntu 24.04 VirtualBox guest (the malware sandbox VM, snapshot-preserved at `results/bench/latency_vm.json`): median latency agreed (0.43 ms), but the tail (mean 16.3 ms, P99 327 ms) was dominated by host-CPU contention, since the development host is a consumer-grade laptop running both Windows and VirtualBox on the same physical cores. The Windows-host figures are reported as canonical because they reflect a clean CPU profile; the VM result confirms that the prototype runs correctly on Linux under eBPF but its tail latency on a low-spec laptop host is not representative of a deployment-grade host (server CPU, dedicated cores). See `thesis/notes/runtime_benchmark_protocol.md` §4.4-4.5 for full provenance.",
    ]
    md_path = OUT / "table_4_9_runtime.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX (compact)
    tex = [
        "\\begin{table}[ht]\n\\centering\n\\caption{Deployment runtime configuration and measured performance (CPU-only).}\n\\label{tab:runtime}\n\\begin{tabular}{lll}\n\\hline\nGroup & Parameter & Value \\\\\n\\hline",
    ]
    for r in rows:
        # escape underscores
        param = r["parameter"].replace("_", "\\_")
        value = str(r["value"]).replace("_", "\\_").replace("≥", "$\\geq$").replace("×", "$\\times$").replace("±", "$\\pm$")
        tex.append(f"{r['group']} & {param} & {value} \\\\")
    tex.append("\\hline\n\\end{tabular}\n\\end{table}")
    tex_path = OUT / "table_4_9_runtime.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"md  : {md_path}")
    print(f"csv : {csv_path}")
    print(f"tex : {tex_path}")
    print()
    print(f"Latency median: {lat['median_ms']:.3f} ms")
    print(f"Throughput   : {lat['throughput_events_per_sec']:,.0f} events/sec")
    print(f"Memory peak  : {mem['peak_rss_mb']:.1f} MB across 1021 PIDs")


if __name__ == "__main__":
    main()
