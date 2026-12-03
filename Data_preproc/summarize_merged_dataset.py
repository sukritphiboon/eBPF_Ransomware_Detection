"""Build a ground-truth summary of the merged v290+v478 tree by
walking the filesystem and reading each run's recording_metadata.json.
Mirrors the schema of dataset_malware_collection_478/
DATASET_SUMMARY_FINAL_20260418_025609.json but with numbers that
match the actual merged filesystem state.

Usage:
    python Data_preproc/summarize_merged_dataset.py \\
        --data-root D:/DataDrive/dataset_merged_v290v478 \\
        --out-json  D:/DataDrive/dataset_merged_v290v478/DATASET_SUMMARY_MERGED.json \\
        --out-md    D:/DataDrive/dataset_merged_v290v478/DATASET_SUMMARY_MERGED.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]
# Skip any subdir whose name contains one of these - covers backups,
# quarantine, and schema/benign snapshots.
SKIP_SUFFIX = ("_backup_", "schema_backup", "Benign_Only_backup")


def _scan_runs(fam_dir: Path) -> list[Path]:
    """Return active (non-backup, non-quarantine) run dirs under a
    family.  The summary intentionally excludes quarantined runs so
    totals reflect the training-eligible dataset."""
    out: list[Path] = []
    if not fam_dir.is_dir():
        return out
    for entry in sorted(fam_dir.iterdir()):
        if not entry.is_dir():
            continue
        if any(s in entry.name for s in SKIP_SUFFIX):
            continue
        out.append(entry)
    return out


def _family_stats(fam_dir: Path) -> dict:
    runs = _scan_runs(fam_dir)
    hashes: Counter = Counter()
    sets_seen: set[str] = set()
    total_mw = 0
    rw_only = 0
    mixed = 0
    unreadable: list[str] = []
    for run in runs:
        meta_fp = run / "recording_metadata.json"
        if not meta_fp.exists():
            unreadable.append(run.name)
            continue
        try:
            m = json.loads(meta_fp.read_text())
        except Exception:
            unreadable.append(run.name)
            continue
        h = m.get("SHA-256", "")
        if h:
            hashes[h[:8]] += 1
        m_set = re.search(r"Set(\d+)", run.name)
        if m_set:
            sets_seen.add(f"Set{m_set.group(1)}")
        ev = m.get("Malware Events (Label 1)", 0) or 0
        total_mw += int(ev)
        if "MIXED" in run.name.upper():
            mixed += 1
        else:
            rw_only += 1
    missing_sets = sorted({f"Set{i}" for i in range(1, 6)} - sets_seen)
    return {
        "runs": len(runs),
        "unique_hashes": len(hashes),
        "sets_covered": sorted(sets_seen),
        "missing_sets": missing_sets,
        "total_mw_events": int(total_mw),
        "rw_only": rw_only,
        "mixed": mixed,
        "hashes": sorted(hashes.keys()),
        "hash_run_counts": dict(sorted(hashes.items())),
        "unreadable": unreadable,
        "coverage_complete": len(missing_sets) == 0 and mixed > 0 and rw_only > 0,
    }


def _benign_stats(data_root: Path) -> dict:
    benign = data_root / "Benign_Only"
    if not benign.is_dir():
        return {"parquets": 0, "total_bytes": 0}
    files = sorted(benign.glob("*.parquet"))
    size = sum(f.stat().st_size for f in files)
    return {
        "parquets": len(files),
        "total_bytes": int(size),
        "total_mb": round(size / 1e6, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-json", type=Path,
                    default=None)
    ap.add_argument("--out-md", type=Path,
                    default=None)
    args = ap.parse_args()

    if not args.data_root.is_dir():
        print(f"[err] not a dir: {args.data_root}")
        return 2

    if args.out_json is None:
        args.out_json = args.data_root / "DATASET_SUMMARY_MERGED.json"
    if args.out_md is None:
        args.out_md = args.data_root / "DATASET_SUMMARY_MERGED.md"

    summary = {
        "dataset_root": str(args.data_root),
        "generated_by": "Data_preproc/summarize_merged_dataset.py",
        "families": {},
        "benign": _benign_stats(args.data_root),
    }

    total_runs = 0
    total_mw_events = 0
    total_hashes = set()
    for fam in FAMILIES:
        s = _family_stats(args.data_root / fam)
        summary["families"][fam] = s
        total_runs += s["runs"]
        total_mw_events += s["total_mw_events"]
        total_hashes.update(s["hashes"])

    summary["totals"] = {
        "families": len([f for f in FAMILIES
                         if summary["families"][f]["runs"] > 0]),
        "total_runs": total_runs,
        "unique_hashes_across_families": len(total_hashes),
        "total_mw_events": total_mw_events,
        "benign_parquets": summary["benign"]["parquets"],
    }

    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    lines: list[str] = []
    lines.append("# Merged v290 + v478 dataset summary\n")
    lines.append(f"- Root: `{args.data_root}`")
    lines.append(f"- Total families: {summary['totals']['families']}")
    lines.append(f"- Total runs: **{summary['totals']['total_runs']}**")
    lines.append(f"- Unique hashes across all families: "
                 f"{summary['totals']['unique_hashes_across_families']}")
    lines.append(f"- Total malware events: "
                 f"**{summary['totals']['total_mw_events']:,}**")
    lines.append(f"- Benign parquets: "
                 f"{summary['benign']['parquets']}  "
                 f"({summary['benign']['total_mb']} MB)\n")

    lines.append("## Per-family breakdown\n")
    lines.append(
        "| Family | Runs | Unique hashes | RW | MIXED | Sets | "
        "MW events | Coverage |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|:-:|")
    for fam in FAMILIES:
        s = summary["families"][fam]
        if s["runs"] == 0:
            continue
        sets_str = "".join(x[-1] for x in sorted(s["sets_covered"]))
        cov = "Complete" if s["coverage_complete"] else "Partial"
        lines.append(
            f"| {fam} | {s['runs']} | {s['unique_hashes']} | "
            f"{s['rw_only']} | {s['mixed']} | {sets_str} | "
            f"{s['total_mw_events']:,} | {cov} |"
        )

    lines.append("\n## Per-family hash breakdown\n")
    for fam in FAMILIES:
        s = summary["families"][fam]
        if s["runs"] == 0:
            continue
        lines.append(f"### {fam}")
        for h, cnt in sorted(s["hash_run_counts"].items(),
                             key=lambda kv: -kv[1]):
            lines.append(f"  - `{h}` -> {cnt} runs")
        if s["missing_sets"]:
            lines.append(f"  - Missing sets: {s['missing_sets']}")
        lines.append("")

    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] JSON: {args.out_json}")
    print(f"[done] MD:   {args.out_md}")
    print(f"\nSummary: {total_runs} runs, "
          f"{summary['totals']['total_mw_events']:,} MW events, "
          f"{summary['benign']['parquets']} benign parquets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
