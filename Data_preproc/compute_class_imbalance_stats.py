"""
Compute class-imbalance statistics for Chapter 4 §3.3.5 of the thesis.

Scans the merged dataset (RW + Mixed malware runs + Benign_Only) and reports:
  1. Process-level benign:malware ratio (total and broken down by source)
  2. Event-level benign:malware ratio (includes Mixed-run benign events)
  3. Share of processes filtered out by `min_tokens_threshold = 10`
     (= fewer than 5 events, since tokenize_event emits 2 tokens per event)
  4. Share of processes with fewer than 10 events (the phrasing used in §3.3.5)

Run:
    python Data_preproc/compute_class_imbalance_stats.py \
        --root C:/Users/sukri/Documents/MyProject/dataset_final_for_ai \
        --out  results/class_imbalance_stats.json

Notes:
 - Uses `recording_filtered.parquet` for malware runs (matches training code).
 - Uses top-level `*.parquet` files in Benign_Only/ (not recording_filtered).
 - Counting is process-level: one PID = one process, label = max(Label) per PID.
 - Event counts are raw rows in the parquet for that PID — no tokenization.
 - The 2-tokens-per-event relationship is documented in `batch_tokenizer.py`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

TOKENS_PER_EVENT = 2
MIN_TOKENS_THRESHOLD = 10
MIN_EVENTS_EQUIV = MIN_TOKENS_THRESHOLD // TOKENS_PER_EVENT  # = 5
THESIS_CLAIM_MIN_EVENTS = 10


def scan_parquet(path: Path) -> list[tuple[int, int]]:
    """Return list of (n_events, label_int) per PID in the parquet."""
    try:
        df = pd.read_parquet(path, columns=["Process ID", "Label"])
    except Exception as exc:
        print(f"  [WARN] skip {path.name}: {exc}")
        return []
    results: list[tuple[int, int]] = []
    for _pid, grp in df.groupby("Process ID"):
        n_events = len(grp)
        label = int(grp["Label"].max() > 0)
        results.append((n_events, label))
    return results


def scan_source(root: Path, source_name: str, file_pattern: str) -> dict:
    """Scan one source (malware RW, malware Mixed, or Benign_Only)."""
    procs: list[tuple[int, int]] = []
    files = sorted(root.rglob(file_pattern))
    for fp in tqdm(files, desc=f"{source_name:16s}"):
        procs.extend(scan_parquet(fp))

    n_procs = len(procs)
    n_events_total = sum(n for n, _ in procs)
    n_benign_procs = sum(1 for _, lbl in procs if lbl == 0)
    n_malware_procs = n_procs - n_benign_procs
    n_benign_events = sum(n for n, lbl in procs if lbl == 0)
    n_malware_events = n_events_total - n_benign_events

    short_lt_token = sum(1 for n, _ in procs if n < MIN_EVENTS_EQUIV)
    short_lt_thesis = sum(1 for n, _ in procs if n < THESIS_CLAIM_MIN_EVENTS)

    return {
        "source": source_name,
        "files_scanned": len(files),
        "processes": n_procs,
        "processes_benign": n_benign_procs,
        "processes_malware": n_malware_procs,
        "events_total": n_events_total,
        "events_benign": n_benign_events,
        "events_malware": n_malware_events,
        f"procs_lt_{MIN_EVENTS_EQUIV}_events": short_lt_token,
        f"procs_lt_{THESIS_CLAIM_MIN_EVENTS}_events": short_lt_thesis,
    }


def family_dirs(root: Path) -> list[Path]:
    return [
        d for d in sorted(root.iterdir())
        if d.is_dir() and d.name not in {"Benign_Only"} and not d.name.startswith(".")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    root: Path = args.root
    assert root.is_dir(), f"root not a directory: {root}"

    malware_rw: list[tuple[int, int]] = []
    malware_mixed: list[tuple[int, int]] = []

    for fam_dir in family_dirs(root):
        run_dirs = [d for d in fam_dir.iterdir() if d.is_dir() and d.name.startswith("RUN_")]
        for run in tqdm(run_dirs, desc=f"{fam_dir.name:16s}"):
            parquet = run / "recording_filtered.parquet"
            if not parquet.exists():
                parquet = run / "recording.parquet"
            if not parquet.exists():
                continue
            bucket = malware_mixed if "MIXED" in run.name.upper() else malware_rw
            bucket.extend(scan_parquet(parquet))

    benign_dir = root / "Benign_Only"
    benign_only: list[tuple[int, int]] = []
    if benign_dir.is_dir():
        for fp in tqdm(sorted(benign_dir.rglob("*.parquet")), desc="Benign_Only     "):
            benign_only.extend(scan_parquet(fp))

    def agg(name: str, procs: list[tuple[int, int]]) -> dict:
        n = len(procs)
        ev = sum(x for x, _ in procs)
        bp = sum(1 for _, l in procs if l == 0)
        mp = n - bp
        be = sum(x for x, l in procs if l == 0)
        me = ev - be
        return {
            "source": name,
            "processes": n,
            "processes_benign": bp,
            "processes_malware": mp,
            "events_total": ev,
            "events_benign": be,
            "events_malware": me,
            f"procs_lt_{MIN_EVENTS_EQUIV}_events": sum(1 for x, _ in procs if x < MIN_EVENTS_EQUIV),
            f"procs_lt_{THESIS_CLAIM_MIN_EVENTS}_events": sum(1 for x, _ in procs if x < THESIS_CLAIM_MIN_EVENTS),
        }

    sources = [
        agg("malware_RW", malware_rw),
        agg("malware_Mixed", malware_mixed),
        agg("benign_only", benign_only),
    ]

    combined = malware_rw + malware_mixed + benign_only
    total = agg("TOTAL", combined)

    total_procs = total["processes"]
    lt_token = total[f"procs_lt_{MIN_EVENTS_EQUIV}_events"]
    lt_thesis = total[f"procs_lt_{THESIS_CLAIM_MIN_EVENTS}_events"]
    pct_training_skip = 100.0 * lt_token / max(total_procs, 1)
    pct_thesis_claim = 100.0 * lt_thesis / max(total_procs, 1)

    ratio_proc = total["processes_benign"] / max(total["processes_malware"], 1)
    ratio_event = total["events_benign"] / max(total["events_malware"], 1)

    report = {
        "sources": sources,
        "totals": total,
        "derived": {
            "process_ratio_benign_to_malware": round(ratio_proc, 3),
            "event_ratio_benign_to_malware": round(ratio_event, 3),
            "pct_processes_below_training_filter": round(pct_training_skip, 2),
            "pct_processes_below_thesis_claim_10_events": round(pct_thesis_claim, 2),
            "training_filter_rule": (
                f"len(tokens) < {MIN_TOKENS_THRESHOLD}  "
                f"-> approx events < {MIN_EVENTS_EQUIV}  "
                f"(since tokenize emits {TOKENS_PER_EVENT} tokens per event)"
            ),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 60)
    print("CLASS IMBALANCE SUMMARY")
    print("=" * 60)
    for s in sources + [total]:
        print(
            f"{s['source']:16s} "
            f"procs={s['processes']:>9,} "
            f"(B={s['processes_benign']:>7,} M={s['processes_malware']:>6,}) "
            f"events={s['events_total']:>12,}"
        )
    d = report["derived"]
    print()
    print(f"Process ratio  benign:malware = {d['process_ratio_benign_to_malware']:.2f} : 1")
    print(f"Event ratio    benign:malware = {d['event_ratio_benign_to_malware']:.3f} : 1")
    print(f"% procs < {MIN_EVENTS_EQUIV} events (training filter):  {d['pct_processes_below_training_filter']:.2f}%")
    print(f"% procs < {THESIS_CLAIM_MIN_EVENTS} events (thesis claim):      {d['pct_processes_below_thesis_claim_10_events']:.2f}%")
    print(f"\nReport written to: {args.out}")


if __name__ == "__main__":
    main()
