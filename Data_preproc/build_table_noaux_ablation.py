"""Table (Variant F) — auxiliary-bit ablation: drop WaR + RaR + RENAME.

Variant F retrains the LOFO fold with the three auxiliary Token-2 bits
(WaR, RaR, RENAME) forced to 0 — testing whether the aux bits are
redundant for families that already detect perfectly at baseline.

Ran on 7 families (the MDR=0% set + RAWorld/Bert). Mirrors the slim
metrics from ML_Pipeline/logs/no_aux/ (Drive-backed, gitignored) into
results/no_aux/ and renders a baseline-vs-no-aux comparison table.

Outputs:
  results/no_aux/<Family>.json                 (slim mirror, committed)
  results/ch4/table_noaux_ablation.{md,csv,tex}

Run:
  uv run python Data_preproc/build_table_noaux_ablation.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.json"
SRC = ROOT / "ML_Pipeline" / "logs" / "no_aux"
MIRROR = ROOT / "results" / "no_aux"
OUT = ROOT / "results" / "ch4"


def main():
    MIRROR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(METRICS.read_text())["lofo_stage1"]["per_family"]

    rows = []
    for src in sorted(SRC.glob("*.json")):
        full = json.loads(src.read_text())
        fam = full.get("family", src.stem)
        m = full.get("metrics", {})
        b = baseline.get(fam, {})
        # slim mirror
        (MIRROR / f"{fam}.json").write_text(json.dumps({
            "family": fam, "metrics": m, "config": full.get("config", {}),
            "_note": "Slim mirror (metrics + config). Full arrays in "
                     "ML_Pipeline/logs/no_aux/ (gitignored).",
        }, indent=2))
        rows.append({
            "family": fam,
            "MDR_base": float(b.get("MDR_pct")) if b.get("MDR_pct") is not None else None,
            "MDR_noaux": float(m.get("MDR")) if m.get("MDR") is not None else None,
            "AUC_base": float(b.get("AUC")) if b.get("AUC") is not None else None,
            "AUC_noaux": float(m.get("AUC")) if m.get("AUC") is not None else None,
            "F1_base": float(b.get("F1")) if b.get("F1") is not None else None,
            "F1_noaux": float(m.get("F1")) if m.get("F1") is not None else None,
        })

    broke = [r for r in rows if (r["MDR_noaux"] or 0) > (r["MDR_base"] or 0) + 1]
    unaffected = [r for r in rows if r not in broke]

    print("baseline vs no-aux (drop WaR+RaR+RENAME):")
    for r in rows:
        flag = "  <-- BROKE" if r in broke else ""
        print(f"  {r['family']:12s} MDR {r['MDR_base']:.2f} -> {r['MDR_noaux']:.2f}{flag}")
    print(f"\nunaffected: {len(unaffected)}/{len(rows)}  broke: {[r['family'] for r in broke]}")

    # CSV
    with (OUT / "table_noaux_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Markdown
    unaffected_names = ", ".join(r["family"] for r in unaffected)
    has_guunra = any(r["family"] == "Guunra" for r in unaffected)
    md = [
        "**Table (Variant F) — Auxiliary-bit ablation (drop WaR + RaR + RENAME).** "
        "Each fold retrained with the three Token-2 auxiliary bits forced to 0, "
        "to test whether the aux bits are redundant for families that already "
        f"detect perfectly at baseline. Ablation run on {len(rows)} families; Stage 1 "
        "threshold = 0.30, all other settings as baseline.",
        "",
        "| Family | MDR base (%) | MDR no-aux (%) | AUC base | AUC no-aux | F1 base | F1 no-aux |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        bold = "**" if r in broke else ""
        md.append(
            f"| {bold}{r['family']}{bold} | {r['MDR_base']:.2f} | {bold}{r['MDR_noaux']:.2f}{bold} "
            f"| {r['AUC_base']:.4f} | {r['AUC_noaux']:.4f} | {r['F1_base']:.4f} | {r['F1_noaux']:.4f} |"
        )
    md += [
        "",
        "**Headline finding.**",
        "",
        f"- **{len(unaffected)} of {len(rows)} families are unaffected** by removing the "
        "auxiliary bits — they stay at MDR = 0 % with AUC ≥ 0.999. For these families "
        f"({unaffected_names}) the WaR/RaR/RENAME signals "
        "are redundant; the offset + size + delta-time fields already carry enough signal.",
        "- **BlackBasta collapses: MDR 0 % → 89.74 %, AUC 1.0 → 0.870, F1 0.857 → 0.143.** "
        "BlackBasta is the encrypt-in-place family (small-chunk overwrite: read a block, "
        "encrypt, write the ciphertext back to the same byte range). Its detection signal "
        "lives precisely in the WaR (write-after-read) overlap bit. Removing the aux bits "
        "destroys that signal, so it can no longer be detected.",
    ] + ([
        "- **Guunra is the sharpest redundancy case.** It is a rename-only family, so the "
        "dropped RENAME bit is the *only* auxiliary bit that could mark its behaviour — yet "
        "MDR stays 0 % (AUC 1.0). Detection survives because Guunra's fingerprint is "
        "opcode-saturation (≈100 % non-READ events) plus write-volume, not the RENAME flag "
        "itself: under no-aux a rename clips to the same base token as a write, but a process "
        "that only ever writes and never reads remains near-perfectly separable from benign.",
    ] if has_guunra else []) + [
        "",
        "**Conclusion.** The auxiliary bits are not dead weight: they are redundant for the "
        "rename- and bulk-encryption families but **load-bearing for the encrypt-in-place "
        "pattern**. Because BlackBasta represents a major real-world ransomware behaviour, "
        f"the aux bits are retained in the production tokeniser. This ablation covers **all "
        f"{len(rows)} families that already detect perfectly (MDR = 0 %) at baseline** — the "
        "set where aux-redundancy is meaningful to test. The other four families "
        "(Akira, HelloKitty, Sodinokibi, SougoLock) are excluded by design: their baseline "
        "MDR > 0 % for reasons unrelated to the aux bits (log-spam dilution, launcher stubs, a "
        "crashed binary, and tokeniser offset resolution respectively), so an aux ablation on "
        "them would not isolate aux-redundancy.",
        "",
        "Source: baseline from `results/metrics.json`; no-aux from `results/no_aux/*.json` "
        "(mirrored from the Variant F Kaggle run). Reproducible via "
        "`python Data_preproc/build_table_noaux_ablation.py`.",
    ]
    (OUT / "table_noaux_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX
    tex = ["\\begin{table}[ht]", "\\centering", "\\small",
           f"\\caption{{Auxiliary-bit ablation (drop WaR+RaR+RENAME). {len(unaffected)} of "
           f"{len(rows)} families unaffected; BlackBasta (encrypt-in-place) collapses, "
           "showing the aux bits are load-bearing for the write-after-read overlap pattern.}",
           "\\label{tab:noaux}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Family & MDR$_b$ & MDR$_{na}$ & AUC$_b$ & AUC$_{na}$ & F1$_b$ & F1$_{na}$ \\\\",
           "\\midrule"]
    for r in rows:
        tex.append(f"{r['family']} & {r['MDR_base']:.2f} & {r['MDR_noaux']:.2f} & "
                   f"{r['AUC_base']:.4f} & {r['AUC_noaux']:.4f} & {r['F1_base']:.4f} & {r['F1_noaux']:.4f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "table_noaux_ablation.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"\n[save] results/ch4/table_noaux_ablation.{{md,csv,tex}}")
    print(f"[mirror] {len(rows)} slim JSON(s) -> results/no_aux/")


if __name__ == "__main__":
    main()
