"""Measure per-path event-cap effect on the Akira 0ee1d284 variant.

Iterates every RUN_*/recording_filtered.parquet under
`dataset_final_for_ai/Akira/` that belongs to hash `0ee1d284...` (the
23 runs where our baseline LOFO model scored prob ~= 0.003 and missed
all detections), and reports -- for several cap values -- how many
events remain, how much the log-spam dominance is reduced, and whether
encryption/rename signals are preserved.

Usage:
    python Data_preproc/measure_cap_effect_on_akira.py \
        --akira-dir dataset_final_for_ai/Akira \
        --out results/akira_cap_effect.json

Outputs a per-run CSV, an aggregate JSON, and a printed thesis-friendly
table.  No model training is performed.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_HASH_PREFIX = "0ee1d284"
CAP_VALUES = [0, 100, 500, 1000, 2000, 5000]  # 0 = no cap (baseline)

LOG_SUFFIX_RE = re.compile(r"\.log$", re.IGNORECASE)
RANSOM_EXT_RE = re.compile(
    r"\.(akira|akiranew|ifire|encrt|monti|royal|bert|sougolock|"
    r"encrypted|locked|crypted|dontdel)$",
    re.IGNORECASE,
)


def apply_cap(df: pd.DataFrame, per_path_cap: int) -> pd.DataFrame:
    """Same logic we would use in _tokenize_file_cached."""
    if per_path_cap <= 0 or "Path Name" not in df.columns:
        return df
    return df.groupby("Path Name", sort=False, group_keys=False).head(per_path_cap)


def discover_target_runs(akira_dir: Path, hash_prefix: str) -> list[Path]:
    runs: list[Path] = []
    for run in sorted(akira_dir.iterdir()):
        if not run.is_dir() or not run.name.startswith("RUN_"):
            continue
        meta = run / "recording_metadata.json"
        if not meta.exists():
            continue
        try:
            info = json.loads(meta.read_text())
        except Exception:
            continue
        sha = str(info.get("SHA-256", "") or "")
        if sha.startswith(hash_prefix):
            runs.append(run)
    return runs


def analyze_run(run_dir: Path) -> dict | None:
    pq = run_dir / "recording_filtered.parquet"
    if not pq.exists():
        pq = run_dir / "recording.parquet"
    if not pq.exists():
        return None
    df = pd.read_parquet(
        pq, columns=["Timestamp", "Process ID", "Label", "OpCode",
                     "Path Name", "Size (Bytes)"],
    )
    mw_pid = df.loc[df["Label"] > 0, "Process ID"].iloc[0]
    g = df[df["Process ID"] == mw_pid].sort_values("Timestamp").reset_index(drop=True)
    # Detect ransom-extension renames / writes once for the uncapped df.
    paths = g["Path Name"].astype(str)
    is_log = paths.str.contains(LOG_SUFFIX_RE, na=False)
    is_ransom_ext = paths.str.contains(RANSOM_EXT_RE, na=False)
    is_write = g["OpCode"] == 1
    is_rename = g["OpCode"] == 5

    out: dict = {
        "run": run_dir.name,
        "mw_pid": int(mw_pid),
        "events_total": int(len(g)),
        "writes": int(is_write.sum()),
        "reads": int((g["OpCode"] == 2).sum()),
        "renames": int(is_rename.sum()),
        "log_events": int(is_log.sum()),
        "ransom_ext_events": int(is_ransom_ext.sum()),
        "ransom_ext_renames": int((is_rename & is_ransom_ext).sum()),
        "ransom_ext_writes_bytes": int(
            g.loc[is_write & is_ransom_ext, "Size (Bytes)"].sum()
        ),
        "per_cap": {},
    }

    for cap in CAP_VALUES:
        c = apply_cap(g, cap)
        c_paths = c["Path Name"].astype(str)
        c_is_log = c_paths.str.contains(LOG_SUFFIX_RE, na=False)
        c_is_ransom_ext = c_paths.str.contains(RANSOM_EXT_RE, na=False)
        c_is_rename = c["OpCode"] == 5
        c_is_write = c["OpCode"] == 1
        c_log = int(c_is_log.sum())
        c_non_log = int(len(c) - c_log)
        out["per_cap"][str(cap)] = {
            "events_retained": int(len(c)),
            "retention_pct": round(100.0 * len(c) / max(len(g), 1), 2),
            "log_events_retained": c_log,
            "non_log_events_retained": c_non_log,
            "dilution_noise_to_signal": round(c_log / max(c_non_log, 1), 2),
            "renames_retained": int(c_is_rename.sum()),
            "rename_retention_pct": round(
                100.0 * c_is_rename.sum() / max(is_rename.sum(), 1), 2
            ),
            "ransom_ext_events_retained": int(c_is_ransom_ext.sum()),
            "ransom_ext_writes_bytes_retained": int(
                c.loc[c_is_write & c_is_ransom_ext, "Size (Bytes)"].sum()
            ),
            "encryption_bytes_retention_pct": round(
                100.0 * c.loc[c_is_write & c_is_ransom_ext, "Size (Bytes)"].sum()
                / max(out["ransom_ext_writes_bytes"], 1),
                2,
            ),
        }
    return out


def aggregate(results: list[dict]) -> dict:
    agg: dict = {"runs": len(results), "per_cap": {}}
    for cap in CAP_VALUES:
        key = str(cap)
        events = [r["per_cap"][key]["events_retained"] for r in results]
        dilution = [r["per_cap"][key]["dilution_noise_to_signal"] for r in results]
        rn_ret = [r["per_cap"][key]["rename_retention_pct"] for r in results]
        enc_ret = [r["per_cap"][key]["encryption_bytes_retention_pct"]
                   for r in results]
        agg["per_cap"][key] = {
            "events_mean": int(np.mean(events)) if events else 0,
            "events_median": int(np.median(events)) if events else 0,
            "dilution_mean": round(float(np.mean(dilution)), 2),
            "rename_retention_pct_mean": round(float(np.mean(rn_ret)), 2),
            "encryption_bytes_retention_pct_mean": round(float(np.mean(enc_ret)), 2),
        }
    return agg


def print_table(results: list[dict], agg: dict) -> None:
    print()
    print("=" * 88)
    print(f"Akira {TARGET_HASH_PREFIX}* — per-cap effect across {len(results)} runs")
    print("=" * 88)
    header = f"{'cap':>6} | {'events (mean)':>14} | {'noise:signal':>13} | " \
             f"{'renames kept':>13} | {'encrypt bytes kept':>18}"
    print(header)
    print("-" * len(header))
    for cap in CAP_VALUES:
        a = agg["per_cap"][str(cap)]
        label = "(no cap)" if cap == 0 else str(cap)
        print(
            f"{label:>6} | "
            f"{a['events_mean']:>14,} | "
            f"{a['dilution_mean']:>12.1f}:1 | "
            f"{a['rename_retention_pct_mean']:>12.1f}% | "
            f"{a['encryption_bytes_retention_pct_mean']:>17.1f}%"
        )
    print()
    # Recommendation
    for cap in CAP_VALUES:
        if cap == 0:
            continue
        a = agg["per_cap"][str(cap)]
        if a["rename_retention_pct_mean"] >= 99 and a["encryption_bytes_retention_pct_mean"] >= 95:
            print(
                f"Recommended cap: {cap}  -> "
                f"dilution {agg['per_cap'][str(cap)]['dilution_mean']:.1f}:1 "
                f"(from {agg['per_cap']['0']['dilution_mean']:.1f}:1), "
                f"{a['rename_retention_pct_mean']:.1f}% renames + "
                f"{a['encryption_bytes_retention_pct_mean']:.1f}% encryption "
                f"bytes preserved."
            )
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--akira-dir", type=Path,
                        default=Path("dataset_final_for_ai/Akira"))
    parser.add_argument("--hash-prefix", type=str, default=TARGET_HASH_PREFIX)
    parser.add_argument("--out", type=Path,
                        default=Path("results/akira_cap_effect.json"))
    parser.add_argument("--csv", type=Path,
                        default=Path("results/akira_cap_effect_per_run.csv"))
    args = parser.parse_args()

    runs = discover_target_runs(args.akira_dir, args.hash_prefix)
    print(f"Found {len(runs)} runs with hash prefix {args.hash_prefix!r}")
    if not runs:
        return

    results: list[dict] = []
    for run in runs:
        r = analyze_run(run)
        if r:
            results.append(r)
            print(f"  {run.name}: {r['events_total']:,} events, "
                  f"{r['renames']} renames, "
                  f"{r['log_events']} log events "
                  f"({100*r['log_events']/max(r['events_total'],1):.1f}%)")

    agg = aggregate(results)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"per_run": results, "aggregate": agg}, indent=2))

    # Per-run CSV for thesis appendix / Ch4 figure.
    rows = []
    for r in results:
        for cap_key, cap_stats in r["per_cap"].items():
            rows.append({
                "run": r["run"],
                "cap": int(cap_key),
                **cap_stats,
            })
    pd.DataFrame(rows).to_csv(args.csv, index=False)

    print_table(results, agg)
    print(f"\nWrote JSON aggregate: {args.out}")
    print(f"Wrote per-run CSV:    {args.csv}")


if __name__ == "__main__":
    main()
