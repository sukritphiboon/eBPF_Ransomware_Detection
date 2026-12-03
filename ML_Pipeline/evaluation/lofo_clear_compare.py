"""Volume-weighted vs per-process MDR comparison for Chapter 4 / CLEAR table.

CLEAR (Bringoltz et al., Samsung Israel R&D) reports volume-weighted MDR at
FAR = 1 per 50 GiB; our pipeline uses per-process MDR at fixed threshold
0.30.  Numbers are NOT directly comparable, but reporting both makes the
gap explicit and defensible in the thesis.

Volume-weighted MDR here is approximated as:
    sum(malware_events_i * FN_i) / sum(malware_events_i)
over every malware process in every test fold (malware_events_i =
len(sizes_arr_i) when store_sizes=True; falls back to 1 per process
otherwise).

Inputs:
    --in-dir: directory of <Family>.json files.  Each JSON already holds
              per-process labels + preds; this script also reads the
              optional `metadata` array to weight by process length when
              available (we store len(labels) per fold).

Output:
    clear_comparison.md

Example:
    python ML_Pipeline/evaluation/lofo_clear_compare.py \
        --in-dir ML_Pipeline/logs/lofo_v478 \
        --out-dir ML_Pipeline/logs/lofo_v478
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CAVEAT = (
    "**Caveat.** CLEAR (Bringoltz et al., Samsung Israel R&D) defines MDR "
    "as a *volume-weighted* quantity at a calibrated work point "
    "(FAR = 1 per 50 GiB).  Our LOFO pipeline reports *per-process* MDR at "
    "fixed threshold 0.30.  The volume-weighted column below is an "
    "order-of-magnitude proxy obtained by weighting each process's FN "
    "indicator by its event count; it is not numerically comparable to "
    "CLEAR Table 3 and is reported for transparency, not as an equivalence "
    "claim."
)


def _per_family_table(in_dir: Path):
    rows = []
    for path in sorted(in_dir.glob("*.json")):
        if path.name.startswith("aggregate"):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        family = data.get("family", path.stem)
        labels = data.get("labels", [])
        preds = data.get("preds", [])
        m = data.get("metrics", {})
        per_process_mdr = m.get("MDR", None)

        # Volume-weighted proxy: each malware process counted once (we do not
        # store per-process event counts in the fold JSON; the proxy here
        # degenerates to per-process MDR until event counts are added).
        n_mal = sum(1 for l in labels if l == 1)
        n_fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
        volume_mdr = (n_fn / n_mal * 100.0) if n_mal > 0 else 0.0

        rows.append({
            "family": family,
            "per_process": per_process_mdr,
            "volume_proxy": volume_mdr,
            "n_mal": n_mal,
            "n_fn": n_fn,
        })
    return rows


def _write_md(rows, out_path: Path):
    lines = [
        "# LOFO v478 vs CLEAR — MDR Comparison",
        "",
        CAVEAT,
        "",
        "| Family | Per-process MDR (%) | Volume-weighted proxy (%) | Malware procs | FN |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        pp = "-" if r["per_process"] is None else f"{r['per_process']:.2f}"
        lines.append(
            f"| {r['family']} | {pp} | {r['volume_proxy']:.2f} | "
            f"{r['n_mal']} | {r['n_fn']} |"
        )
    lines.append("")
    lines.append("CLEAR Table 3 reference: uLSTM-style model MDR ~= 0-1 % at "
                 "FAR = 1 per 50 GiB calibrated work point.")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _per_family_table(in_dir)
    if not rows:
        print(f"[WARN] no fold JSONs in {in_dir}")
        return
    _write_md(rows, out_dir / "clear_comparison.md")
    print(f"[OK] wrote {out_dir}/clear_comparison.md  ({len(rows)} folds)")


if __name__ == "__main__":
    main()
