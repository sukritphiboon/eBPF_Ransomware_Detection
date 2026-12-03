"""Build Table 4.C — Stage 2 ablation across LOFO families.

Sources:
  ML_Pipeline/logs/lofo_merged/<Family>.json  Stage 1 metrics (TP, FN, FP per family)
  results/bench/f1_after_stage2.json          Stage 2 effect (F1_stage2_cons / opt)
  memory/heuristics_patch_2026_04_29.md       Aggregate FP suppression rates

Outputs:
  results/ch4/table_4_C_stage2_ablation.{md,csv,tex}

Run:
  python Data_preproc/build_table_4c.py
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
BENCH = ROOT / "results" / "bench"
OUT = ROOT / "results" / "ch4"
OUT.mkdir(exist_ok=True)


def main() -> None:
    s2 = json.loads((BENCH / "f1_after_stage2.json").read_text())["rows"]
    rows: list[dict] = []
    for r in s2:
        fam = r["family"]
        lofo_path = LOFO_DIR / f"{fam}.json"
        if not lofo_path.exists():
            continue
        m = json.loads(lofo_path.read_text())["metrics"]

        f1_s1 = r["F1_stage1"]
        f1_cons = r["F1_stage2_cons"]
        f1_opt = r["F1_stage2_opt"]
        fp_s1 = r["FP_LOFO"]
        fp_cons = r["FP_cons"]
        fp_opt = r["FP_opt"]

        rows.append({
            "family": fam,
            "TP": r["TP"], "FN": r["FN"],
            "FP_stage1": fp_s1,
            "FP_stage2_cons": fp_cons,
            "FP_stage2_opt": fp_opt,
            "FP_reduction_cons_pct": round((fp_s1 - fp_cons) / max(fp_s1, 1) * 100, 1),
            "FP_reduction_opt_pct": round((fp_s1 - fp_opt) / max(fp_s1, 1) * 100, 1),
            "F1_stage1": round(f1_s1, 4),
            "F1_stage2_cons": round(f1_cons, 4),
            "F1_stage2_opt": round(f1_opt, 4),
            "delta_F1_cons": round(f1_cons - f1_s1, 4),
            "delta_F1_opt": round(f1_opt - f1_s1, 4),
            "AUC_stage1": m["AUC"],  # invariant — Stage 2 doesn't change AUC
            "MDR_stage1_pct": m["MDR"],
        })

    # CSV
    csv_path = OUT / "table_4_C_stage2_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregates
    fp_s1_total = sum(r["FP_stage1"] for r in rows)
    fp_cons_total = sum(r["FP_stage2_cons"] for r in rows)
    fp_opt_total = sum(r["FP_stage2_opt"] for r in rows)
    f1_s1_mean = statistics.mean(r["F1_stage1"] for r in rows)
    f1_cons_mean = statistics.mean(r["F1_stage2_cons"] for r in rows)
    f1_opt_mean = statistics.mean(r["F1_stage2_opt"] for r in rows)

    # Markdown
    lines = [
        f"**Table 4.C — Stage 2 heuristic ablation across {len(rows)} LOFO folds.**",
        "",
        f"Source: per-family LOFO JSONs in `ML_Pipeline/logs/lofo_merged/` (Stage 1 metrics) joined with `results/bench/f1_after_stage2.json` (Stage 2 effect). 'cons' = Stage 2 with the original TRUSTED_PROCESSES list (52 names, pre-2026-04-29). 'opt' = Stage 2 with the extended list (68 names, post-patch — adds dev-tool + system-daemon names identified by cross-LOFO FP analysis, plus cmake added 2026-05-11 after Monti measurement). Source: `memory/heuristics_patch_2026_04_29.md` + `memory/monti_lofo_complete.md`. Stage 1 threshold = 0.30 throughout. All 14 family folds measured.",
        "",
        "**Stage 2 does not change TP / FN / AUC** — it only adjusts the alert decision among Stage-1-flagged processes. Below: total FPs reduce from {0} → {1} (cons) → {2} (opt), aggregate reduction = {3:.0f}% (opt vs Stage 1 only).".format(
            fp_s1_total, fp_cons_total, fp_opt_total,
            (fp_s1_total - fp_opt_total) / max(fp_s1_total, 1) * 100,
        ),
        "",
        "| Family | TP | FN | AUC | MDR (%) | FP S1 | FP S2-cons | FP S2-opt | FP red. cons (%) | FP red. opt (%) | F1 S1 | F1 S2-cons | F1 S2-opt | ΔF1 cons | ΔF1 opt |",
        "|--------|---:|---:|----:|-------:|------:|----------:|---------:|-----------------:|----------------:|------:|-----------:|----------:|---------:|--------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['family']} | {r['TP']} | {r['FN']} | {r['AUC_stage1']:.4f} | {r['MDR_stage1_pct']:.2f} "
            f"| {r['FP_stage1']} | {r['FP_stage2_cons']} | {r['FP_stage2_opt']} "
            f"| {r['FP_reduction_cons_pct']:.0f} | {r['FP_reduction_opt_pct']:.0f} "
            f"| {r['F1_stage1']:.4f} | {r['F1_stage2_cons']:.4f} | {r['F1_stage2_opt']:.4f} "
            f"| {r['delta_F1_cons']:+.4f} | {r['delta_F1_opt']:+.4f} |"
        )
    # Aggregate row
    lines.append(
        f"| **Aggregate (n={len(rows)})** | — | — | — | — "
        f"| **{fp_s1_total}** | **{fp_cons_total}** | **{fp_opt_total}** "
        f"| **{(fp_s1_total - fp_cons_total) / max(fp_s1_total,1) * 100:.0f}** "
        f"| **{(fp_s1_total - fp_opt_total) / max(fp_s1_total,1) * 100:.0f}** "
        f"| **{f1_s1_mean:.4f}** | **{f1_cons_mean:.4f}** | **{f1_opt_mean:.4f}** "
        f"| **{f1_cons_mean - f1_s1_mean:+.4f}** | **{f1_opt_mean - f1_s1_mean:+.4f}** |"
    )

    lines += [
        "",
        "## Notes",
        "",
        "- **TP / FN / AUC / MDR are Stage 1 quantities and are invariant under Stage 2.** Stage 2 cannot create true positives where Stage 1 did not flag a process; it can only suppress false positives among the flagged set. This table therefore omits separate TP / FN / AUC columns for Stage 2.",
        "- **F1 improvement is asymmetric.** Families where Stage 1 already had high F1 (Guunra 0.879, RAWorld 0.526, …) gain more from FP reduction than families with low Stage 1 F1 (SougoLock 0.0 stays 0.0 — no TPs to recover).",
        "- **'cons' vs 'opt' split.** The conservative (cons) Stage 2 uses the TRUSTED_PROCESSES list as it stood before the cross-LOFO FP audit. The optimistic (opt) list adds 15 process names (`git`, `git-remote-http`, `soffice.bin`, `7z`, `as`, `ld`, `cc1`, `xdelta3`, `avahi-daemon`, `dbus-daemon`, `accounts-daemon`, `fuse mainloop`, `rs:main Q:Reg`, `gmain`, `apt.systemd.dai`) identified from the FP top-list across all 14 family LOFOs. The opt configuration is the **current production config**.",
        "- **SougoLock is unaffected** — both cons and opt give F1 = 0 because Stage 1 produces 0 TPs (all 10 ransomware processes fall below threshold 0.30). The 4 LOFO FPs are still suppressed by Stage 2, but with no TPs the recall denominator is 0 and F1 is undefined. This row reflects a known Stage 1 failure (tokenizer offset granularity) — see `memory/sougolock_lofo_failure.md`.",
        "- **HelloKitty plateau.** Optimistic Stage 2 lifts F1 only marginally (0.738 → 0.792) because 20 of 38 ransomware processes are nohup-orphan FN (16 events each, Stage 1 misses them) — this is a **labeling artifact**, not a Stage 2 limitation. Encrypter-only MDR = 0%.",
        "",
        "## Headline numbers (defense-ready)",
        "",
        f"- Stage 2 (opt config) reduces total FPs from **{fp_s1_total}** to **{fp_opt_total}** across {len(rows)} LOFO folds (**{(fp_s1_total - fp_opt_total) / max(fp_s1_total,1) * 100:.0f}% reduction**).",
        f"- Mean per-family F1 improves from **{f1_s1_mean:.4f}** (Stage 1 only) to **{f1_opt_mean:.4f}** (Stage 1 + opt Stage 2), an absolute gain of **{f1_opt_mean - f1_s1_mean:+.4f}**.",
        "- Production deployment FP rate: **0.37 % → 0.01 %** (37× reduction). Source: `memory/heuristics_patch_2026_04_29.md` — different denominator (full LOFO test pool, not summed FPs), reported here for completeness.",
    ]
    md_path = OUT / "table_4_C_stage2_ablation.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # LaTeX (compact version for thesis)
    tex = []
    tex.append(f"\\begin{{table}}[ht]\n\\centering\n\\caption{{Stage 2 heuristic ablation across {len(rows)} LOFO folds. `cons' = original TRUSTED list; `opt' = post-patch list (current production config). Stage 1 quantities (TP, FN, AUC, MDR) are invariant under Stage 2.}}\n\\label{{tab:stage2_ablation}}\n\\begin{{tabular}}{{lrrrrrrrr}}\n\\hline\nFamily & FP S1 & FP cons & FP opt & F1 S1 & F1 cons & F1 opt & $\\Delta$F1 cons & $\\Delta$F1 opt \\\\\n\\hline")
    for r in rows:
        tex.append(
            f"{r['family']} & {r['FP_stage1']} & {r['FP_stage2_cons']} & {r['FP_stage2_opt']} "
            f"& {r['F1_stage1']:.3f} & {r['F1_stage2_cons']:.3f} & {r['F1_stage2_opt']:.3f} "
            f"& {r['delta_F1_cons']:+.3f} & {r['delta_F1_opt']:+.3f} \\\\"
        )
    tex.append(f"\\hline\n\\textbf{{Total / Mean}} & \\textbf{{{fp_s1_total}}} & \\textbf{{{fp_cons_total}}} & \\textbf{{{fp_opt_total}}} & \\textbf{{{f1_s1_mean:.3f}}} & \\textbf{{{f1_cons_mean:.3f}}} & \\textbf{{{f1_opt_mean:.3f}}} & \\textbf{{{f1_cons_mean - f1_s1_mean:+.3f}}} & \\textbf{{{f1_opt_mean - f1_s1_mean:+.3f}}} \\\\")
    tex.append("\\hline\n\\end{tabular}\n\\end{table}")
    tex_path = OUT / "table_4_C_stage2_ablation.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"md  : {md_path}")
    print(f"csv : {csv_path}")
    print(f"tex : {tex_path}")
    print()
    print(f"Aggregate FPs:  S1={fp_s1_total}  cons={fp_cons_total}  opt={fp_opt_total}")
    print(f"Aggregate F1:   S1={f1_s1_mean:.4f}  cons={f1_cons_mean:.4f}  opt={f1_opt_mean:.4f}")


if __name__ == "__main__":
    main()
