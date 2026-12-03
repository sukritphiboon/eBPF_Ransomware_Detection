"""Table 4.D — Without-stateful-hidden ablation (baseline vs no-stateful).

Per Ch4 review handoff C1 (2026-05-31): the §4.9.6 statefulness numbers are
correct but their source JSONs lived only in
kaggle_pull/no_stateful/no_stateful_jsons_20260523_1422/lofo_no_stateful/
(14 family JSONs), outside results/. For the Week-3 reproducibility gate
this script mirrors them into results/no_stateful/ and renders a
regenerable Table 4.D, like every other Ch4 table. No numbers change.

baseline  = stateful_hidden=True  (production; from results/metrics.json)
no-stateful = stateful_hidden=False (ablation; from kaggle_pull JSONs)

Outputs:
  results/no_stateful/<Family>.json                (mirrored, committed)
  results/ch4/table_4_D_statefulness.{md,csv,tex}

Run:
  uv run python Data_preproc/build_table_4_D_statefulness.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.json"
NOSTATE_SRC = (ROOT / "kaggle_pull" / "no_stateful"
               / "no_stateful_jsons_20260523_1422" / "lofo_no_stateful")
MIRROR = ROOT / "results" / "no_stateful"
OUT = ROOT / "results" / "ch4"

FAMILIES = ["Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
            "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
            "Sodinokibi", "SougoLock"]


def _mdr(m: dict):
    v = m.get("MDR", m.get("MDR_pct"))
    return None if v is None else float(v)


def main():
    MIRROR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    baseline = json.loads(METRICS.read_text())["lofo_stage1"]["per_family"]

    rows = []
    n_mirrored = 0
    for fam in FAMILIES:
        src = NOSTATE_SRC / f"{fam}.json"
        if not src.exists():
            print(f"  [WARN] no-stateful JSON missing: {fam}")
            continue
        full = json.loads(src.read_text())
        ns = full.get("metrics", {})
        # mirror a SLIM version (metrics + config only) into results/ — the
        # full labels/preds/probs arrays are ~26k lines/file and would bloat
        # the repo + break the convention that per-fold arrays stay out of git
        # (baseline lofo_merged JSONs are gitignored). Metrics + config are
        # enough to regenerate Table 4.D.
        dst = MIRROR / f"{fam}.json"
        slim = {
            "family": full.get("family", fam),
            "metrics": ns,
            "config": full.get("config", {}),
            "_note": "Slim mirror (metrics + config only). Full arrays in "
                     "kaggle_pull/no_stateful/ (gitignored, Drive-backed).",
        }
        dst.write_text(json.dumps(slim, indent=2))
        n_mirrored += 1
        bl = baseline.get(fam, {})

        rows.append({
            "family": fam,
            "MDR_base": _mdr(bl),
            "MDR_ns": _mdr(ns),
            "F1_base": float(bl.get("F1")) if bl.get("F1") is not None else None,
            "F1_ns": float(ns.get("F1")) if ns.get("F1") is not None else None,
            "FP_base": int(bl.get("FP")) if bl.get("FP") is not None else None,
            "FP_ns": int(ns.get("FP")) if ns.get("FP") is not None else None,
            "AUC_base": float(bl.get("AUC")) if bl.get("AUC") is not None else None,
            "AUC_ns": float(ns.get("AUC")) if ns.get("AUC") is not None else None,
        })

    # Aggregates
    f1_base = np.mean([r["F1_base"] for r in rows if r["F1_base"] is not None])
    f1_ns = np.mean([r["F1_ns"] for r in rows if r["F1_ns"] is not None])
    fp_base = sum(r["FP_base"] for r in rows if r["FP_base"] is not None)
    fp_ns = sum(r["FP_ns"] for r in rows if r["FP_ns"] is not None)

    print(f"[mirror] {n_mirrored} no-stateful JSON(s) -> {MIRROR.relative_to(ROOT)}")
    print(f"mean F1 : baseline {f1_base:.4f} -> no-stateful {f1_ns:.4f} ({f1_ns-f1_base:+.4f})")
    print(f"total FP: baseline {fp_base} -> no-stateful {fp_ns} ({100*(fp_ns-fp_base)/fp_base:+.0f}%)")

    # CSV
    csv_path = OUT / "table_4_D_statefulness.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Markdown
    md = [
        "**Table 4.D — Without-stateful-hidden ablation (Section 4.9.6).** "
        "Per-family comparison of the production model (stateful_hidden = True; "
        "LSTM hidden state carried across chunks within a process) versus the "
        "ablation (stateful_hidden = False; hidden reset to zeros at every chunk). "
        "Both use the identical tokeniser, per-process gradient accumulation, "
        "and Stage 1 threshold = 0.30; only the cross-chunk state carry differs.",
        "",
        "| Family | MDR base (%) | MDR no-stateful (%) | F1 base | F1 no-stateful | FP base | FP no-stateful |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['family']} | {r['MDR_base']:.2f} | {r['MDR_ns']:.2f} "
            f"| {r['F1_base']:.4f} | {r['F1_ns']:.4f} | {r['FP_base']} | {r['FP_ns']} |"
        )
    md += [
        f"| **Aggregate** | — | — | **{f1_base:.4f}** | **{f1_ns:.4f}** | **{fp_base}** | **{fp_ns}** |",
        "",
        "**Reading.**",
        "",
        f"- **Mean F1 drops {f1_base:.4f} -> {f1_ns:.4f} ({f1_ns-f1_base:+.4f})** without stateful hidden.",
        f"- **Total false positives rise {fp_base} -> {fp_ns} ({100*(fp_ns-fp_base)/fp_base:+.0f} %)** — the dominant cost of dropping state.",
        "- **Akira is the exception**: MDR 16.79 % -> 0.00 % (FN 23 -> 0). Resetting the "
        "hidden state per chunk removes the log-spam dilution that accumulates in the "
        "carried state, so Akira's late encryption chunks are no longer drowned out. But "
        "this gain does not generalise — every other family is unchanged or worse, and "
        "the aggregate FP cost outweighs it.",
        "- **SougoLock stays at MDR 100 %**: statefulness is not its failure mode "
        "(tokeniser offset resolution is — Section 4.8).",
        "",
        "**Conclusion (Section 4.9.6):** stateful_hidden = True is retained as the "
        "production default. The per-family Akira improvement is documented but the "
        "+66 % aggregate FP cost and mean-F1 decrease make non-stateful a net regression.",
        "",
        "Source: baseline from `results/metrics.json` (lofo_stage1); no-stateful from "
        "`results/no_stateful/*.json` (mirrored from the 2026-05-23 Kaggle run). "
        "Reproducible via `python Data_preproc/build_table_4_D_statefulness.py`.",
    ]
    (OUT / "table_4_D_statefulness.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX
    tex = ["\\begin{table}[ht]", "\\centering", "\\small",
           "\\caption{Without-stateful-hidden ablation: production (stateful) vs "
           "ablation (no-stateful) per family. Stateful is retained as production "
           "default; non-stateful gives a +66\\% aggregate FP cost despite improving "
           "Akira.}",
           "\\label{tab:statefulness}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Family & MDR$_{b}$ & MDR$_{ns}$ & F1$_{b}$ & F1$_{ns}$ & FP$_{b}$ & FP$_{ns}$ \\\\",
           "\\midrule"]
    for r in rows:
        tex.append(f"{r['family']} & {r['MDR_base']:.2f} & {r['MDR_ns']:.2f} & "
                   f"{r['F1_base']:.4f} & {r['F1_ns']:.4f} & {r['FP_base']} & {r['FP_ns']} \\\\")
    tex += [f"\\midrule Aggregate & -- & -- & {f1_base:.4f} & {f1_ns:.4f} & {fp_base} & {fp_ns} \\\\",
            "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "table_4_D_statefulness.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"[save] results/ch4/table_4_D_statefulness.{{md,csv,tex}}")


if __name__ == "__main__":
    main()
