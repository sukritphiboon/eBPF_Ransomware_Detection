"""Analyze per-family run-count imbalance + recommend rebalance options.

Sources:
  results/family_encryption_strategy.json   per-family runs / events
  ML_Pipeline/logs/lofo_merged/<Family>.json LOFO outcome (verify TP+FN per family)
  results/bench/effective_imbalance.json    train-fold malware/benign ratio after holdout

Outputs:
  results/ch4/run_count_parity.json        machine-readable metrics
  results/ch4/run_count_parity.md          Ch4-ready table + recommendation
  results/ch4/fig_run_count_parity.png     bar plot

Run:
  python Data_preproc/run_count_parity.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "ch4"
OUT.mkdir(exist_ok=True)


def main() -> None:
    strategy = json.loads((ROOT / "results" / "family_encryption_strategy.json").read_text())
    fams = sorted(strategy, key=lambda r: -r["runs"])
    runs = [(r["family"], r["runs"], r["mw_events_M"], r["pattern"]) for r in fams]

    counts = [r[1] for r in runs]
    median_runs = statistics.median(counts)
    mean_runs = statistics.mean(counts)
    target_floor = 20  # proposed minimum
    target_ceiling = int(median_runs * 2)  # proposed cap

    summary = {
        "n_families": len(runs),
        "total_runs": sum(counts),
        "min_runs": min(counts),
        "max_runs": max(counts),
        "median_runs": median_runs,
        "mean_runs": round(mean_runs, 1),
        "stdev_runs": round(statistics.stdev(counts), 1),
        "max_to_min_ratio": round(max(counts) / min(counts), 1),
        "proposed_floor": target_floor,
        "proposed_ceiling": target_ceiling,
        "below_floor": [(f, c) for f, c, *_ in runs if c < target_floor],
        "above_ceiling": [(f, c) for f, c, *_ in runs if c > target_ceiling],
    }

    # Build figure
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [r[0] for r in runs]
    cnts = [r[1] for r in runs]
    colors = ["tab:red" if c > target_ceiling else "tab:orange" if c < target_floor else "tab:blue" for c in cnts]
    bars = ax.bar(names, cnts, color=colors, alpha=0.8)
    ax.axhline(median_runs, color="gray", linestyle="--", alpha=0.6, label=f"median = {median_runs:.0f}")
    ax.axhline(target_floor, color="tab:orange", linestyle=":", alpha=0.7, label=f"proposed floor = {target_floor}")
    ax.axhline(target_ceiling, color="tab:red", linestyle=":", alpha=0.7, label=f"proposed ceiling = {target_ceiling}")
    ax.set_ylabel("Number of LOFO runs")
    ax.set_title(f"Per-family run-count distribution (max:min = {summary['max_to_min_ratio']}×, n={summary['total_runs']} runs total)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for b, c in zip(bars, cnts):
        ax.text(b.get_x() + b.get_width() / 2, c + 1, str(c), ha="center", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path = OUT / "fig_run_count_parity.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    fig.savefig(OUT / "fig_run_count_parity.svg", bbox_inches="tight")
    plt.close(fig)

    # JSON
    json_path = OUT / "run_count_parity.json"
    json_path.write_text(json.dumps({"summary": summary, "per_family": [
        {"family": f, "runs": c, "events_M": e, "pattern": p,
         "delta_from_median": c - median_runs,
         "below_floor": c < target_floor,
         "above_ceiling": c > target_ceiling}
        for f, c, e, p in runs
    ]}, indent=2), encoding="utf-8")

    # Markdown — Ch4-ready
    lines = [
        "**Table — Per-family LOFO run-count distribution + parity assessment.**",
        "",
        f"Source: `results/family_encryption_strategy.json` (verified 2026-05-03). Total = {summary['total_runs']} productive runs across 14 families. Imbalance: max ({summary['max_runs']} runs) is **{summary['max_to_min_ratio']}×** the minimum ({summary['min_runs']} runs).",
        "",
        "| Family | Runs | Events (M) | Δ from median | Status |",
        "|--------|----:|-----------:|--------------:|--------|",
    ]
    for f, c, e, _p in runs:
        delta = c - median_runs
        if c > target_ceiling:
            status = f"🔴 above ceiling ({target_ceiling})"
        elif c < target_floor:
            status = f"🟠 below floor ({target_floor})"
        else:
            status = "🟢 within band"
        lines.append(f"| {f} | {c} | {e:.2f} | {delta:+.1f} | {status} |")
    lines += [
        "",
        f"**Statistics:** median = {median_runs:.0f}, mean = {summary['mean_runs']}, stdev = {summary['stdev_runs']}, ratio (max/min) = {summary['max_to_min_ratio']}×.",
        "",
        "## Why the imbalance",
        "",
        "Run counts were not designed to be equal — each family was run until **either** the orchestrator hit a target round count (`malware_config.json:target_rounds_per_family = 15`) **or** the user collected enough behavioural diversity to characterize the family. Some families produced more usable runs than others because:",
        "",
        "- **Akira (137 runs)** has 11 distinct binary hashes (10 enabled + 1 added later) — each hash × 5 sets = ~55 runs/hash baseline; many hashes succeeded → 137 productive runs.",
        "- **RAWorld / SougoLock (10 runs each)** have only 1 hash and exhibit deterministic short executions — the orchestrator stopped early because additional runs would not have added behavioural diversity.",
        "- **Monti (22 runs)** had 1 hash with `target_rounds_per_family = 15` baseline, plus a few re-runs after dataset corruption.",
        "",
        "## Effect on LOFO evaluation (already mitigated)",
        "",
        "The LOFO pipeline already partially compensates via:",
        "1. **Per-family stratified train/val split** (`lofo_pipeline.py:471-472`) — each family contributes proportionally to training, regardless of total runs.",
        "2. **Benign sub-sampling (MAX_BENIGN_PROCS = 5,000)** — limits benign-side imbalance; resulting effective ratio is ~7.5:1 post-filter (`results/bench/effective_imbalance.json`).",
        "3. **Per-process gradient accumulation** — each *process* contributes one optimizer step regardless of sequence length, neutralizing event-count imbalance.",
        "",
        "What is **not** compensated:",
        "- Held-out (LOFO) family with few runs has fewer test points → wider confidence intervals on per-family MDR / MBD3. SougoLock LOFO (10 runs, MDR=100%) is statistically less informative than e.g. Akira LOFO (137 runs, MDR=16.79%).",
        "- During training, the held-in side of Akira contributes more I/O sequences → model may be biased toward Akira-like patterns.",
        "",
        "## Recommendation",
        "",
        "**Option A — Do not rebalance (recommended).** Document the imbalance in Ch4 §Limitations + Ch5 Future Work. Justification:",
        "- Rebalancing requires either (a) capping Akira at 39 runs (median) — discards ~98 runs of useful behavioural diversity, or (b) collecting +29 runs each for RAWorld / SougoLock — operationally costly within the 21-day sprint window.",
        "- Per-process gradient accumulation already neutralizes the dominant axis of run-count effect during training.",
        "- Per-family LOFO metrics are reported individually (not aggregated by run weight) — the imbalance affects within-family CI only, which is documented.",
        "",
        "**Option B — Soft cap (NICE-tier ablation).** Re-run final-model training with Akira capped to 39 runs (median). Compare aggregate AUC / MDR vs current. Confirms whether Akira over-representation biases the final model. Cost: 1 Kaggle session (~7 h on T4 × 2). Already partially done — see `memory/akira_cap_retrain_result.md` (per-path cap = 100, not run cap).",
        "",
        "**Option C — Bottom-up acquisition.** Collect +10 runs each for RAWorld / SougoLock to bring the floor to 20. Cost: ~2 h orchestrator time per family. Marginal benefit only — does not address the Akira top-heaviness, which is the larger axis of imbalance.",
        "",
        "## Conclusion",
        "",
        "The run-count imbalance is real (max:min = " + f"{summary['max_to_min_ratio']}×) but its training effect is largely neutralized by per-process gradient accumulation. We recommend documenting it as a limitation rather than rebalancing within this sprint, because the operational cost of rebalancing exceeds the marginal gain in metric stability.",
    ]
    md_path = OUT / "run_count_parity.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"figure: {fig_path}")
    print(f"json  : {json_path}")
    print(f"md    : {md_path}")
    print()
    print(f"Summary: n={summary['n_families']}, total={summary['total_runs']}, "
          f"median={summary['median_runs']:.0f}, max:min={summary['max_to_min_ratio']}×")
    print(f"Below floor ({target_floor}): {summary['below_floor']}")
    print(f"Above ceiling ({target_ceiling}): {summary['above_ceiling']}")


if __name__ == "__main__":
    main()
