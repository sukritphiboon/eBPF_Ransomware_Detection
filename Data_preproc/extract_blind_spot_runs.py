"""Extract sensor blind-spot runs from recording_metadata.json files.

Outputs Table 4.10 source data:
  - results/table_4_10_blind_spots.csv       (raw rows)
  - results/table_4_10_blind_spots.tex       (LaTeX table — summary by family/hash)
  - results/table_4_10_blind_spots.md        (Markdown preview)

Per the user's earlier C2/sensor analysis, ~57 runs are flagged with
'Sensor Blind Spot (pwritev/io_uring)' = True in their recording metadata.
Most are Akira variants B/C/D (vectored-I/O encryption); the rest are Guunra
(rename-only, possibly using a syscall the sensor does not hook).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

DATASET = Path("dataset_final_for_ai")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


def hash_prefix_from_run(run_dir: Path) -> str | None:
    """Try to extract the SHA-256 prefix from the run's metadata."""
    meta_p = run_dir / "recording_metadata.json"
    if not meta_p.exists():
        return None
    try:
        m = json.load(open(meta_p, encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(m, dict):
        return None
    # Try canonical names
    for k in ["SHA-256", "Hash Prefix", "SHA256 Prefix", "hash_prefix",
             "sha256_prefix", "Malware Hash", "hash"]:
        v = m.get(k)
        if v:
            return str(v)[:8]
    return None


def event_mix_profile(run_dir: Path) -> dict:
    """Quick profile from precomputed parquet (counts by OpCode for malware events)."""
    pq = run_dir / "recording_filtered.parquet"
    if not pq.exists():
        pq = run_dir / "recording.parquet"
    if not pq.exists():
        return {}
    try:
        df = pd.read_parquet(pq, columns=["OpCode", "Label"])
    except Exception:
        return {}
    mw = df[df["Label"] == 1]
    n = len(mw)
    if n == 0:
        return {}
    return {
        "n_events": int(n),
        "writes": int((mw["OpCode"] == 1).sum()),
        "reads":  int((mw["OpCode"] == 2).sum()),
        "renames": int((mw["OpCode"] == 5).sum()),
    }


def main() -> None:
    rows = []
    for fam_dir in sorted(DATASET.iterdir()):
        if not fam_dir.is_dir() or fam_dir.name == "Benign_Only":
            continue
        for run_dir in sorted(fam_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            meta_p = run_dir / "recording_metadata.json"
            if not meta_p.exists():
                continue
            try:
                m = json.load(open(meta_p, encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(m, dict):
                continue
            flagged = m.get("Sensor Blind Spot (pwritev/io_uring)")
            if flagged is not True:
                continue

            mix = event_mix_profile(run_dir)
            rows.append({
                "Family": fam_dir.name,
                "Hash": hash_prefix_from_run(run_dir) or "?",
                "Run": run_dir.name,
                **mix,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No blind-spot runs found.")
        return

    print(f"Found {len(df)} blind-spot runs:")
    by_fam = df.groupby("Family").size().to_dict()
    for fam, n in sorted(by_fam.items()):
        print(f"  {fam}: {n}")

    df.to_csv(OUT_DIR / "table_4_10_blind_spots.csv", index=False)

    # ---- Summary table for thesis (collapsed by family + hash) ----
    if "writes" in df.columns:
        agg = df.groupby(["Family", "Hash"]).agg(
            n_runs=("Run", "count"),
            sum_events=("n_events", "sum"),
            sum_writes=("writes", "sum"),
            sum_reads=("reads", "sum"),
            sum_renames=("renames", "sum"),
        ).reset_index()

        # Compute event-mix percentages
        def pct(part, total):
            return f"{(part/total*100):.1f}\\%" if total else "0\\%"

        # ---- LaTeX ----
        lines = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\caption{Runs flagged for sensor blind-spots "
                     r"(\texttt{pwritev}/\texttt{io\_uring}).  Aggregated by "
                     r"family and SHA-256 prefix.}")
        lines.append(r"\label{tab:sensor_blind_spots}")
        lines.append(r"\begin{tabular}{llrrrrr}")
        lines.append(r"\toprule")
        lines.append(r"\textbf{Family} & \textbf{Hash} & \textbf{Runs}"
                     r" & \textbf{Events} & \textbf{W \%} & \textbf{R \%}"
                     r" & \textbf{RN \%} \\")
        lines.append(r"\midrule")
        last_fam = None
        for _, r in agg.iterrows():
            fam_cell = r["Family"] if r["Family"] != last_fam else ""
            last_fam = r["Family"]
            tot = max(r["sum_events"], 1)
            lines.append(
                f"{fam_cell} & \\texttt{{{r['Hash']}}} & {r['n_runs']}"
                f" & {r['sum_events']:,} & {pct(r['sum_writes'], tot)}"
                f" & {pct(r['sum_reads'], tot)}"
                f" & {pct(r['sum_renames'], tot)} \\\\"
            )
        lines.append(r"\midrule")
        total_runs = int(agg["n_runs"].sum())
        total_evt = int(agg["sum_events"].sum())
        total_w = int(agg["sum_writes"].sum())
        total_r = int(agg["sum_reads"].sum())
        total_rn = int(agg["sum_renames"].sum())
        lines.append(
            f"\\textbf{{Total}} & --- & \\textbf{{{total_runs}}}"
            f" & \\textbf{{{total_evt:,}}} & \\textbf{{{pct(total_w, total_evt)}}}"
            f" & \\textbf{{{pct(total_r, total_evt)}}}"
            f" & \\textbf{{{pct(total_rn, total_evt)}}} \\\\"
        )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append("")
        lines.append(r"\vspace{0.3em}")
        lines.append(r"\begin{flushleft}")
        lines.append(r"\footnotesize")
        lines.append(r"\textit{Notes.}  Runs whose recording metadata sets "
                     r"\texttt{Sensor Blind Spot (pwritev/io_uring) = true} "
                     r"after manual review.  These runs likely emit a "
                     r"non-trivial fraction of writes via \texttt{pwritev} or "
                     r"\texttt{io\_uring} — system calls the prototype eBPF "
                     r"sensor (V4.7) does not hook.  The captured event "
                     r"distribution is therefore dominated by \texttt{rename} "
                     r"calls (the final encryption-extension step) rather "
                     r"than \texttt{write} events.  W\,/\,R\,/\,RN denote "
                     r"WRITE\,/\,READ\,/\,RENAME shares of malware-labelled "
                     r"events.  Mitigation is a future-work item "
                     r"(\S5.X.4).")
        lines.append(r"\end{flushleft}")
        lines.append(r"\end{table}")
        (OUT_DIR / "table_4_10_blind_spots.tex").write_text(
            "\n".join(lines), encoding="utf-8"
        )

        # ---- Markdown preview ----
        md = ["| Family | Hash | Runs | Events | W % | R % | RN % |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for _, r in agg.iterrows():
            tot = max(r["sum_events"], 1)
            md.append(
                f"| {r['Family']} | `{r['Hash']}` | {r['n_runs']} "
                f"| {r['sum_events']:,} | {r['sum_writes']/tot*100:.1f}% "
                f"| {r['sum_reads']/tot*100:.1f}% "
                f"| {r['sum_renames']/tot*100:.1f}% |"
            )
        (OUT_DIR / "table_4_10_blind_spots.md").write_text(
            "\n".join(md) + "\n", encoding="utf-8"
        )

        print()
        print("Aggregated:")
        print(agg.to_string(index=False))

    print()
    print(f"Saved:")
    for ext in ("csv", "tex", "md"):
        p = OUT_DIR / f"table_4_10_blind_spots.{ext}"
        if p.exists():
            print(f"  {p}")


if __name__ == "__main__":
    main()
