"""Recompute Table 4.7/4.10 (sensor blind-spot runs) directly from raw parquet,
bypassing the stale `Sensor Blind Spot (pwritev/io_uring)` metadata field.

Root cause of the original undercount: `orchestrator_malware_final.py` added the
`MW OpCode Write/Read/Rename` + `Sensor Blind Spot` fields to recording_metadata.json
partway through data collection (between 2026-04-11 and 2026-04-14). Runs recorded
before that date have NO such field at all, and the old extraction script
(`extract_blind_spot_runs.py`) treated "field missing" the same as "flagged=False",
silently excluding them. This script recomputes the same heuristic
(write < 1000 AND rename > 1000, malware-labelled events only) from the parquet
directly for every run, regardless of metadata schema version.

Output:
  results/ch4/table_4_7_sensor_blind_spots_corrected.csv  (per-run rows)
  results/ch4/table_4_7_sensor_blind_spots_corrected.md   (aggregated by family/hash)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATASET = Path("dataset_final_for_ai")
OUT_DIR = Path("results/ch4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FAMILIES = ["Akira", "Guunra"]


def hash_prefix_from_metadata(run_dir: Path) -> str | None:
    meta_p = run_dir / "recording_metadata.json"
    if not meta_p.exists():
        return None
    try:
        m = json.load(open(meta_p, encoding="utf-8"))
    except Exception:
        return None
    for k in ["SHA-256", "Hash Prefix", "SHA256 Prefix", "hash_prefix", "sha256_prefix", "Malware Hash", "hash"]:
        v = m.get(k)
        if v:
            return str(v)[:8]
    return None


def main() -> None:
    rows = []
    for family in FAMILIES:
        fam_dir = DATASET / family
        if not fam_dir.is_dir():
            print(f"[skip] {fam_dir} missing")
            continue
        for run_dir in sorted(fam_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            pq = run_dir / "recording_filtered.parquet"
            if not pq.exists():
                pq = run_dir / "recording.parquet"
            if not pq.exists():
                continue
            try:
                df = pd.read_parquet(pq, columns=["OpCode", "Label"])
            except Exception as e:
                print(f"[warn] {run_dir.name}: {e}")
                continue
            mw = df[df["Label"] == 1]
            n = len(mw)
            if n == 0:
                continue
            writes = int((mw["OpCode"] == 1).sum())
            reads = int((mw["OpCode"] == 2).sum())
            renames = int((mw["OpCode"] == 5).sum())
            is_blind_spot = (writes < 1000 and renames > 1000)
            if not is_blind_spot:
                continue

            h = hash_prefix_from_metadata(run_dir) or "?"
            rows.append({
                "family": family,
                "hash_prefix": h,
                "run_id": run_dir.name,
                "mw_events": n,
                "writes": writes,
                "reads": reads,
                "renames": renames,
            })

    df_all = pd.DataFrame(rows)
    if df_all.empty:
        print("No blind-spot runs found.")
        return

    df_all.to_csv(OUT_DIR / "table_4_7_sensor_blind_spots_corrected.csv", index=False)

    agg = df_all.groupby(["family", "hash_prefix"]).agg(
        n_runs=("run_id", "count"),
        sum_events=("mw_events", "sum"),
        sum_writes=("writes", "sum"),
        sum_reads=("reads", "sum"),
        sum_renames=("renames", "sum"),
    ).reset_index()

    md = ["**Table 4.7 (corrected)** Per-hash opcode breakdown for the Akira and Guunra "
          "runs affected by vectored-I/O sensor blind-spots, recomputed directly from "
          "raw parquet (not the stale metadata field — see recompute_blind_spot_runs.py "
          "docstring for why the original table undercounted).",
          "",
          "| Family | Hash | Runs | Events | W % | R % | RN % |",
          "|---|---|---:|---:|---:|---:|---:|"]
    last_fam = None
    for _, r in agg.sort_values(["family", "hash_prefix"]).iterrows():
        tot = max(r["sum_events"], 1)
        fam_cell = r["family"] if r["family"] != last_fam else ""
        last_fam = r["family"]
        md.append(
            f"| {fam_cell} | `{r['hash_prefix']}` | {r['n_runs']} "
            f"| {r['sum_events']:,} | {r['sum_writes']/tot*100:.1f}% "
            f"| {r['sum_reads']/tot*100:.1f}% "
            f"| {r['sum_renames']/tot*100:.1f}% |"
        )
    total_runs = int(agg["n_runs"].sum())
    total_evt = int(agg["sum_events"].sum())
    total_w = int(agg["sum_writes"].sum())
    total_r = int(agg["sum_reads"].sum())
    total_rn = int(agg["sum_renames"].sum())
    md.append(
        f"| **Total** | — | **{total_runs}** | **{total_evt:,}** "
        f"| **{total_w/total_evt*100:.1f}%** | **{total_r/total_evt*100:.1f}%** "
        f"| **{total_rn/total_evt*100:.1f}%** |"
    )
    (OUT_DIR / "table_4_7_sensor_blind_spots_corrected.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    print(f"[saved] {OUT_DIR / 'table_4_7_sensor_blind_spots_corrected.csv'}")
    print(f"[saved] {OUT_DIR / 'table_4_7_sensor_blind_spots_corrected.md'}")
    print()
    print(agg.to_string(index=False))
    print()
    print(f"Total runs: {total_runs} (old table said 57)")


if __name__ == "__main__":
    main()
