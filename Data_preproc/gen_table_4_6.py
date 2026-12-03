"""Table 4.6 — Per-group MBD3 quantiles (KB).

Per Cowork handoff thesis/notes/handoffs/tab46_regen_handoff.md
(2026-05-28, author-confirmed): Tab 4.6 must use the SAME behavioural
partition as Table 4.5 in §4.4.1 — the G1/G2/G3 (7/1/6) partition —
NOT the earlier 5/5/4 split from the first version of
family_encryption_strategy.json. Same group names with different family
assignments across two tables is a defense-critical inconsistency, so
the partition is now unified on the Table 4.5 definition.

The canonical group assignment is now stored as the `group` +
`group_label` fields in results/family_encryption_strategy.json and is
read from there (single source of truth) rather than hardcoded.

Terminology note: these are "behavioural groups", NOT "clusters" — the
partition is a manual, behaviour-oriented categorisation by the WRITE:
RENAME ratio, not the output of a formal clustering algorithm.

SougoLock is excluded from quantile computation because its MBD3_KB is
undefined (MDR = 100 %, no detection); it stays listed in G1 but its
value is dropped from the G1 quantile row. Guunra (MBD3_KB = 0.0,
the only G2 family) is included as 0.0 — it is detected instantly via
rename ops, so zero write bytes precede detection.

Outputs:
  results/ch4/table_4_6_mbd3_clusters.{md,csv,tex}

Run:
  uv run python Data_preproc/gen_table_4_6.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
STRATEGY_JSON = ROOT / "results" / "family_encryption_strategy.json"
OUT = ROOT / "results" / "ch4"
OUT.mkdir(parents=True, exist_ok=True)


def load_groups() -> dict[str, list[str]]:
    """Read the canonical G1/G2/G3 partition from family_encryption_strategy.json."""
    strat = json.loads(STRATEGY_JSON.read_text())
    # Map the bare label to the G-prefixed display label used in the table.
    g_prefix = {
        "Encryption-dominant": "G1 Encryption-dominant",
        "Rename-dominant": "G2 Rename-dominant",
        "Bimodal / Mixed": "G3 Bimodal / Mixed",
    }
    order = ["G1 Encryption-dominant", "G2 Rename-dominant", "G3 Bimodal / Mixed"]
    groups: dict[str, list[str]] = {lbl: [] for lbl in order}
    for item in strat:
        groups[g_prefix[item["group_label"]]].append(item["family"])
    return groups


CLUSTER = load_groups()


def load_family_mbd3() -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for jf in sorted(LOFO_DIR.glob("*.json")):
        d = json.loads(jf.read_text())
        fam = d.get("family", jf.stem)
        m = d.get("metrics", {})
        mbd3 = m.get("MBD3_KB")
        if mbd3 is None:
            out[fam] = None
            continue
        try:
            v = float(mbd3)
            if v != v:  # NaN
                out[fam] = None
                continue
            out[fam] = v
        except (TypeError, ValueError):
            out[fam] = None
    return out


def quantile_row(label: str, vals: list[float]) -> dict:
    arr = np.array(vals)
    return {
        "Cluster": label,
        "N": len(vals),
        "Min_KB": float(arr.min()),
        "P25_KB": float(np.percentile(arr, 25)),
        "Median_KB": float(np.median(arr)),
        "P75_KB": float(np.percentile(arr, 75)),
        "P95_KB": float(np.percentile(arr, 95)),
        "Max_KB": float(arr.max()),
    }


def fmt_kb(v: float) -> str:
    """Format a KB value: comma-separated 1dp; add (X MB) hint at >= 100,000 KB."""
    s = f"{v:,.1f}"
    if v >= 100_000:
        s += f" ({v/1024:,.0f} MB)"
    return s


def main():
    fam_mbd3 = load_family_mbd3()

    print("=" * 64)
    print("Per-family MBD3 (KB) — verification against CLAUDE.md LOFO Status")
    print("=" * 64)
    for cluster, fams in CLUSTER.items():
        print(f"\n{cluster}:")
        for f in fams:
            v = fam_mbd3.get(f)
            if v is None:
                print(f"  {f:13s}  N/A (excluded — MDR = 100 %)")
            else:
                print(f"  {f:13s}  {fmt_kb(v)}")

    rows: list[dict] = []
    for cluster, fams in CLUSTER.items():
        vals = [fam_mbd3[f] for f in fams if fam_mbd3.get(f) is not None]
        if vals:
            rows.append(quantile_row(cluster, vals))

    # All-families aggregate (excluding SougoLock)
    all_vals = [v for v in fam_mbd3.values() if v is not None]
    rows.append(quantile_row("All families*", all_vals))

    print()
    print("=" * 64)
    print("Per-cluster quantile summary:")
    print("=" * 64)
    for r in rows:
        print(
            f"  {r['Cluster']:22s}  n={r['N']:2d}  "
            f"Min={r['Min_KB']:>10,.1f}  Median={r['Median_KB']:>10,.1f}  "
            f"P75={r['P75_KB']:>10,.1f}  Max={r['Max_KB']:>14,.1f}"
        )

    # CSV
    csv_path = OUT / "table_4_6_mbd3_clusters.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Markdown
    md = [
        "**Table 4.6 — Per-group MBD3 quantiles (KB).** "
        "Bytes-to-detection summary statistics aggregated by behavioural "
        "group, computed across the 14 LOFO holdouts. The groups are the "
        "same G1/G2/G3 behaviour-oriented partition used in Table 4.5 "
        "(by WRITE:RENAME ratio); they are a manual categorisation, **not "
        "the output of a formal clustering algorithm.** "
        "Per-process fixed-threshold definition (decision threshold = 0.30, "
        "chunk size = 100); **not numerically comparable to CLEAR Table 3** "
        "which uses a volume-weighted FAR-calibrated work point at the storage "
        "block layer (see §4.9 / §5 of the threshold provenance writeup).",
        "",
        "| Group | N | Min (KB) | P25 (KB) | Median (KB) | P75 (KB) | P95 (KB) | Max (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        label = f"**{r['Cluster']}**" if r["Cluster"].startswith("All") else r["Cluster"]
        md.append(
            f"| {label} | {r['N']} | "
            f"{fmt_kb(r['Min_KB'])} | {fmt_kb(r['P25_KB'])} | {fmt_kb(r['Median_KB'])} | "
            f"{fmt_kb(r['P75_KB'])} | {fmt_kb(r['P95_KB'])} | {fmt_kb(r['Max_KB'])} |"
        )
    md += [
        "",
        "**Notes.**",
        "",
        "- *SougoLock excluded (MDR = 100 %, no detection occurred — MBD3 is undefined).* "
        "It remains a member of G1 (Encryption-dominant) by behaviour, but its undefined MBD3 is dropped from the G1 quantile row. "
        "All quantile rows above are computed over the 13 detected families; the All-families row aggregates the same 13 values.",
        "- G2 (Rename-dominant) contains only one family, Guunra, which appears at 0.0 KB because it is detected on rename events alone — zero ciphertext bytes are written before the first alert. The single-family group is a property of the present 14-family dataset, not a methodological choice.",
        "- The P75 of each row is the conventional MBD3 reporting point; the Min / Median / Max columns give the within-cluster spread that the single-point MBD3_KB in the per-family LOFO JSON does not expose.",
        "- Numbers in parentheses (X MB) are provided for rows where the KB value exceeds 100,000 (~100 MB) for readability; they are exact unit conversions, not separate measurements.",
        "",
        "Source: `ML_Pipeline/logs/lofo_merged/*.json` (per-family `metrics.MBD3_KB`). "
        "Cluster definitions: `results/family_encryption_strategy.json` and "
        "`Data_preproc/plot_figure_4_7.py:32-36`. "
        "Reproducible via `python Data_preproc/gen_table_4_6.py`.",
    ]
    md_path = OUT / "table_4_6_mbd3_clusters.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX (booktabs)
    tex = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        "\\caption{Per-group MBD3 quantiles (KB) across the 14 LOFO holdouts, using the G1/G2/G3 behaviour-oriented partition of Table 4.5. SougoLock is excluded (MDR = 100\\%, no detection); the All-families row aggregates the 13 detected families.}",
        "\\label{tab:mbd3-groups}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Group & $N$ & Min & P25 & Median & P75 & P95 & Max \\\\",
        "\\midrule",
    ]
    for r in rows:
        label = r["Cluster"].replace("*", "\\textsuperscript{*}")
        tex.append(
            f"{label} & {r['N']} & "
            f"{r['Min_KB']:,.1f} & {r['P25_KB']:,.1f} & {r['Median_KB']:,.1f} & "
            f"{r['P75_KB']:,.1f} & {r['P95_KB']:,.1f} & {r['Max_KB']:,.1f} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    tex_path = OUT / "table_4_6_mbd3_clusters.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print()
    print(f"[save] {md_path.relative_to(ROOT)}")
    print(f"[save] {csv_path.relative_to(ROOT)}")
    print(f"[save] {tex_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
