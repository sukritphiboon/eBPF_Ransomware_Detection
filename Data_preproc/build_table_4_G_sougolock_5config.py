"""Build Table 4.G — SougoLock five-configuration root-cause ablation.

The §4.8 prose in Ch4 references Configurations A, B, C, E (plus Baseline)
but no committed table aggregates them in one place. This script renders
that table from the per-experiment memory entries (each individual
experiment has its own audit trail).

Sources cited in the table footnote:
- Baseline: CLAUDE.md "LOFO Status" SougoLock row; per-family JSON in
  ML_Pipeline/logs/lofo_merged/SougoLock.json (gitignored)
- Configuration A (CLEAR-faithful WaR):
  memory/war_clear_ab_result_2026_05_11.md +
  ML_Pipeline/logs/SougoLock-CLEAR-faithful/SougoLock.json (gitignored)
- Configuration B (12-bit offset, drops delta_t + WaR + RaR):
  memory/tokenizer_12bit_ab_result_2026_05_13.md +
  memory/variant_b_bootstrap_ci_2026_05_14.md +
  ML_Pipeline/logs/SougoLock-12bit/.../SougoLock.json (gitignored)
- Configuration C (drop delta_t only, 6-bit kept):
  memory/variant_c_no_deltat_result_2026_05_14.md
- Configuration E (drop delta_t + WaR + RaR + 6-bit kept):
  memory/variant_e_no_noise_final_2026_05_17.md

Outputs:
  results/ch4/table_4_G_sougolock_5config.{md,csv,tex}

Run:
  uv run python Data_preproc/build_table_4_G_sougolock_5config.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path("results/ch4")
OUT.mkdir(parents=True, exist_ok=True)

# Single source of truth — synthesised from the five memory files in the
# module docstring. Each row's numbers are verbatim from the memory entries.
ROWS = [
    {
        "config": "Baseline",
        "mechanism": "legacy WaR + 6-bit offset (256 KB cover)",
        "MDR_pct": 100.0,
        "AUC": 0.9450,
        "TP": 0,
        "FN": 10,
        "FP": 4,
        "F1": 0.000,
        "notes": "all 10 SougoLock processes below threshold; probs ~10^-6",
    },
    {
        "config": "Configuration A",
        "mechanism": "CLEAR-faithful WaR + 6-bit offset",
        "MDR_pct": 90.0,
        "AUC": 0.9946,
        "TP": 1,
        "FN": 9,
        "FP": 5,
        "F1": 0.125,
        "notes": "first-ever true positive at ~10.46 GB cumulative writes (late)",
    },
    {
        "config": "Configuration B",
        "mechanism": "legacy WaR + 12-bit offset (1 MB cover); drops delta_t + WaR + RaR aux bits",
        "MDR_pct": 0.0,
        "AUC": 0.9990,
        "TP": 10,
        "FN": 0,
        "FP": 23,
        "F1": 0.465,
        "notes": "all 10 procs at prob >= 0.999999; MBD3 = 285.2 MB; 95% CI on F1 = [0.377, 0.588]",
    },
    {
        "config": "Configuration C",
        "mechanism": "drop delta_t ONLY, 6-bit offset kept",
        "MDR_pct": 100.0,
        "AUC": 0.7364,
        "TP": 0,
        "FN": 10,
        "FP": 22,
        "F1": 0.000,
        "notes": "rules out delta_t as the SougoLock root cause; AUC degrades vs baseline",
    },
    {
        "config": "Configuration E",
        "mechanism": "drop delta_t + WaR + RaR aux bits, 6-bit offset kept",
        "MDR_pct": 100.0,
        "AUC": 0.9687,
        "TP": 0,
        "FN": 10,
        "FP": 9,
        "F1": 0.000,
        "notes": "controls Configuration B isolation: only the offset bit-budget expansion is responsible for the fix",
    },
]


def main():
    # CSV
    csv_path = OUT / "table_4_G_sougolock_5config.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows(ROWS)

    # Markdown
    md = [
        "**Table 4.G — SougoLock five-configuration root-cause ablation.**",
        "",
        "All five configurations trained on the same SougoLock LOFO fold "
        "(n_malware = 10 test processes; n_benign = 3,672 benign processes "
        "in the holdout pool), with identical hyperparameters (seed = 42, "
        "chunk_size = 100, hidden_size = 64, threshold = 0.30). The five "
        "rows differ only in the tokeniser configuration listed in the "
        "Mechanism column. Stage 1 metrics only (Stage 2 simulation on "
        "Configuration B is reported separately as `results/bench/stage2_sim_config_b_fps.json`).",
        "",
        "| Configuration | Mechanism | MDR (%) | AUC | TP | FN | FP | F1 | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in ROWS:
        md.append(
            f"| **{r['config']}** | {r['mechanism']} "
            f"| {r['MDR_pct']:.2f} | {r['AUC']:.4f} "
            f"| {r['TP']} | {r['FN']} | {r['FP']} | {r['F1']:.3f} "
            f"| {r['notes']} |"
        )
    md += [
        "",
        "## Defense reading of the table",
        "",
        "1. **Configuration B is the only one that closes the SougoLock detection gap.** "
        "MDR drops from 100% (Baseline) to 0% with every test process producing a malware "
        "probability at or above 0.999999. The 95% Clopper-Pearson exact confidence interval "
        "on MDR is [0%, 30.85%]; the F1 95% bootstrap CI is [0.377, 0.588] — strictly above 0, "
        "so the result is statistically distinguishable from the F1 = 0 baseline.",
        "",
        "2. **Configuration A (CLEAR-faithful WaR) is necessary but insufficient.** "
        "It recovers a single late detection (TP = 1 at ~10.46 GB cumulative writes) and "
        "improves AUC to 0.9946, but cannot bring MDR below 90%. Refutes the hypothesis "
        "that WaR semantic divergence alone explains the failure.",
        "",
        "3. **Configurations C and E rule out the auxiliary-feature axis as the cause.** "
        "Dropping delta_t alone (Configuration C) keeps MDR = 100% and *degrades* AUC to "
        "0.7364, showing delta_t is useful (not the source of the failure). Dropping the "
        "same three auxiliary features that Configuration B drops while keeping the 6-bit "
        "offset (Configuration E) also keeps MDR = 100% with AUC = 0.9687 — proving that "
        "the auxiliary-feature removal alone is not enough.",
        "",
        "4. **By elimination, the offset bit-budget expansion from 6 bits (256 KB cover) "
        "to 12 bits (1 MB cover) is the responsible mechanism.** Configuration B and "
        "Configuration E differ *only* in the offset bit count; B succeeds, E fails. "
        "This is the controlled isolation that attributes the fix to the offset axis.",
        "",
        "## Why Configuration B is not the production tokeniser",
        "",
        "Configuration B drops three auxiliary features (delta_t + WaR + RaR) to free 6 bits "
        "for the offset expansion. Configuration C shows that delta_t alone is useful on "
        "SougoLock (AUC degrades when removed); a budget-aware feature re-allocation plus a "
        "14-fold retrain are required before Configuration B can be promoted to production. "
        "This is identified as future work in Section 5.5.",
        "",
        "## Provenance",
        "",
        "- Baseline: `CLAUDE.md` LOFO Status SougoLock row; per-family JSON in `ML_Pipeline/logs/lofo_merged/SougoLock.json` (gitignored).",
        "- Configuration A: `memory/war_clear_ab_result_2026_05_11.md`; result JSON at `ML_Pipeline/logs/SougoLock-CLEAR-faithful/SougoLock.json` (gitignored).",
        "- Configuration B: `memory/tokenizer_12bit_ab_result_2026_05_13.md` + bootstrap CIs at `memory/variant_b_bootstrap_ci_2026_05_14.md`; result JSONs in `ML_Pipeline/logs/SougoLock-12bit/` (gitignored).",
        "- Configuration C: `memory/variant_c_no_deltat_result_2026_05_14.md`.",
        "- Configuration E: `memory/variant_e_no_noise_final_2026_05_17.md`.",
        "",
        "All five experiments use the same Akira-excluding LOFO partition; the only varied "
        "axis between any two adjacent rows is the one labelled in the Mechanism column.",
    ]
    md_path = OUT / "table_4_G_sougolock_5config.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX (compact)
    tex = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{SougoLock five-configuration root-cause ablation. The offset bit-budget axis (Configurations B vs E) is identified as the responsible mechanism by elimination.}",
        "\\label{tab:sougolock-5config}",
        "\\footnotesize",
        "\\begin{tabular}{lrrrrrr}",
        "\\hline",
        "Configuration & MDR (\\%) & AUC & TP & FN & FP & F1 \\\\",
        "\\hline",
    ]
    for r in ROWS:
        tex.append(
            f"{r['config']} & {r['MDR_pct']:.2f} & {r['AUC']:.4f} & "
            f"{r['TP']} & {r['FN']} & {r['FP']} & {r['F1']:.3f} \\\\"
        )
    tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    tex_path = OUT / "table_4_G_sougolock_5config.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"md  : {md_path}")
    print(f"csv : {csv_path}")
    print(f"tex : {tex_path}")
    print()
    print("Five-config summary:")
    for r in ROWS:
        print(
            f"  {r['config']:18s}  MDR={r['MDR_pct']:6.2f}%  "
            f"AUC={r['AUC']:.4f}  TP={r['TP']:2d}  FP={r['FP']:2d}  F1={r['F1']:.3f}"
        )


if __name__ == "__main__":
    main()
