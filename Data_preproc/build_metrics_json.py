"""Aggregate authoritative metric files into a single results/metrics.json.

Sources (all must already exist):
  - ML_Pipeline/logs/lofo_merged/<Family>.json   per-family LOFO metrics (13/14)
  - results/bench/test_metrics.json              final-model test split (Stage 1, threshold=0.30)
  - results/bench/latency.json                   inference latency on CPU
  - results/bench/f1_after_stage2.json           per-family Stage 2 F1 (cons / opt)
  - results/bench/effective_imbalance.json       class-imbalance ratios
  - results/family_encryption_strategy.json      per-family encryption strategy
  - results/ch4/table_4_7_noise_filter.md        noise filter event reduction + WaR/RaR

Output:
  - results/metrics.json   flat object indexed by section, with source paths embedded.

Run:
  python Data_preproc/build_metrics_json.py
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOFO_DIR = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
BENCH = ROOT / "results" / "bench"
RESULTS = ROOT / "results"

EXPECTED_FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_lofo() -> dict:
    per_family: dict[str, dict] = {}
    missing: list[str] = []
    for fam in EXPECTED_FAMILIES:
        p = LOFO_DIR / f"{fam}.json"
        if not p.exists():
            missing.append(fam)
            continue
        m = load_json(p)["metrics"]
        per_family[fam] = {
            "MDR_pct": m["MDR"],
            "AUC": m["AUC"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1": m["F1"],
            "TP": m["TP"], "FN": m["FN"], "FP": m["FP"], "TN": m["TN"],
            "MBD3_KB": m["MBD3_KB"],
        }
    completed = list(per_family.keys())
    aggregate = {}
    if completed:
        aggregate = {
            "n_completed": len(completed),
            "n_total_planned": len(EXPECTED_FAMILIES),
            "mean_AUC": round(statistics.mean(v["AUC"] for v in per_family.values()), 4),
            "mean_MDR_pct": round(statistics.mean(v["MDR_pct"] for v in per_family.values()), 2),
            "mean_F1_stage1": round(statistics.mean(v["F1"] for v in per_family.values()), 4),
            "median_MBD3_KB": round(statistics.median(v["MBD3_KB"] for v in per_family.values() if v["MBD3_KB"] is not None and v["MBD3_KB"] > 0), 1),
        }
    return {
        "source": "ML_Pipeline/logs/lofo_merged/<Family>.json",
        "threshold": 0.30,
        "stage": "Stage 1 (uLSTM only)",
        "completed_families": completed,
        "missing_families": missing,
        "per_family": per_family,
        "aggregate": aggregate,
    }


def collect_final_model() -> dict:
    test_path = BENCH / "test_metrics.json"
    if test_path.exists():
        test = load_json(test_path)
        return {
            "source": "results/bench/test_metrics.json",
            "model_file": "models/clear_ulstm_merged_final.pth",
            "params": 182849,
            "stage": "Stage 1 only (no heuristic)",
            "threshold": test["threshold"],
            "n_procs": test["n_procs"],
            "n_malware": test["n_malware"],
            "n_benign": test["n_benign"],
            "TP": test["TP"], "FN": test["FN"], "FP": test["FP"], "TN": test["TN"],
            "MDR_pct": test["MDR_pct"],
            "Recall": test["Recall"],
            "Precision_raw": test["Precision"],
            "F1_raw": test["F1"],
            "AUC": test["AUC"],
            "note": "Precision/F1 are raw on imbalanced test split (Stage 1 only). Use Stage 2 F1 in f1_after_stage2.json for headline numbers.",
        }
    # Fallback: test_metrics.json was on Drive and is not committed in the repo.
    # Use the documented values from memory/final_model_evaluation_2026_04_29.md
    # (same source Tab 4.8 uses), flagged so the absence is auditable.
    return {
        "source": "memory/final_model_evaluation_2026_04_29.md (test_metrics.json not in repo — Drive-only)",
        "model_file": "models/clear_ulstm_merged_final.pth",
        "params": 182849,
        "stage": "Stage 1 only (no heuristic)",
        "threshold": 0.30,
        "n_procs": 71073, "n_malware": 6, "n_benign": 71067,
        "TP": 6, "FN": 0, "FP": 788, "TN": 70279,
        "MDR_pct": 0.0, "Recall": 1.0,
        "Precision_raw": 0.0076, "F1_raw": 0.015, "AUC": 0.9998,
        "note": "Memory-cited fallback (test_metrics.json not committed). Stage 1 only; "
                "Precision/F1 raw on imbalanced split — use Stage 2 F1 for headline.",
    }


def collect_latency() -> dict:
    lat = load_json(BENCH / "latency.json")
    return {
        "source": "results/bench/latency.json",
        "device": lat["device"],
        "events_per_chunk": lat["events_per_chunk"],
        "median_ms": round(lat["median_ms"], 3),
        "mean_ms": round(lat["mean_ms"], 3),
        "p95_ms": round(lat["p95_ms"], 3),
        "p99_ms": round(lat["p99_ms"], 3),
        "throughput_events_per_sec": round(lat["throughput_events_per_sec"], 0),
    }


def collect_stage2_f1() -> dict:
    rows = load_json(BENCH / "f1_after_stage2.json")["rows"]
    cons = [r["F1_stage2_cons"] for r in rows]
    opt = [r["F1_stage2_opt"] for r in rows]
    return {
        "source": "results/bench/f1_after_stage2.json",
        "n_families": len(rows),
        "F1_stage1_min": round(min(r["F1_stage1"] for r in rows), 4),
        "F1_stage1_max": round(max(r["F1_stage1"] for r in rows), 4),
        "F1_stage2_cons_min": round(min(cons), 4),
        "F1_stage2_cons_max": round(max(cons), 4),
        "F1_stage2_cons_mean": round(statistics.mean(cons), 4),
        "F1_stage2_opt_min": round(min(opt), 4),
        "F1_stage2_opt_max": round(max(opt), 4),
        "F1_stage2_opt_mean": round(statistics.mean(opt), 4),
        "per_family": rows,
    }


def collect_imbalance() -> dict:
    d = load_json(BENCH / "effective_imbalance.json")
    folds = d["per_fold"]
    return {
        "source": "results/bench/effective_imbalance.json",
        "constants": d["constants"],
        "global": d["global"],
        "post_filter_BvsM_mean": round(statistics.mean(f["ratio_post_filter_BvsM"] for f in folds), 2),
        "post_filter_BvsM_min": round(min(f["ratio_post_filter_BvsM"] for f in folds), 2),
        "post_filter_BvsM_max": round(max(f["ratio_post_filter_BvsM"] for f in folds), 2),
    }


def collect_noise_filter() -> dict:
    """Noise filter == process-name blacklist {wc,pgrep,ps,awk,top,dirname}.

    Reads the CURRENT v478-portion measurements from their source JSONs
    (self-syncing — no hardcoded numbers). Supersedes the deprecated
    2026-04-09 v478 508-file snapshot (events 936M/683M/-27%, WaR
    17.37->23.82, RaR 25.13->32.71), which is preserved under
    `_superseded` for the audit trail only — do NOT cite those.
    """
    eff = json.loads((BENCH / "v478_filter_effect.json").read_text())
    bl = json.loads((BENCH / "blacklist_war_rar_v478.json").read_text())
    ae = eff["all_events"]
    rb, ra = bl["rates_before"], bl["rates_after"]
    d = bl["deltas_pp"]
    return {
        "source_events": "results/bench/v478_filter_effect.json",
        "source_war_rar": "results/bench/blacklist_war_rar_v478.json",
        "scope": eff["provenance"]["scope"],
        "events_before_M": round(ae["before_filter"] / 1e6, 1),
        "events_after_M": round(ae["after_filter"] / 1e6, 1),
        "events_reduction_pct": ae["pct_reduction"],
        "WaR_per_event_before_pct": rb["WaR_per_event_pct"],
        "WaR_per_event_after_pct": ra["WaR_per_event_pct"],
        "WaR_per_event_delta_pp": d["WaR_per_event"],
        "RaR_per_event_before_pct": rb["RaR_per_event_pct"],
        "RaR_per_event_after_pct": ra["RaR_per_event_pct"],
        "RaR_per_event_delta_pp": d["RaR_per_event"],
        "WaR_per_write_before_pct": rb["WaR_per_write_pct"],
        "WaR_per_write_after_pct": ra["WaR_per_write_pct"],
        "RaR_per_read_before_pct": rb["RaR_per_read_pct"],
        "RaR_per_read_after_pct": ra["RaR_per_read_pct"],
        "recommended_denominator": "per-event (matches war_per_event_overall convention)",
        "note": "Blacklist and noise filter are the same mechanism (§3.3.6). "
                "Numbers are the current 280-run v478 portion, consistent with "
                "Tab 4.7. F1 lift not measured.",
        "_superseded": {
            "note": "DEPRECATED 2026-04-09 v478 508-file snapshot — do NOT cite.",
            "events_before_M": 936, "events_after_M": 683, "events_reduction_pct": 27.0,
            "WaR_before_pct": 17.37, "WaR_after_pct": 23.82,
            "RaR_before_pct": 25.13, "RaR_after_pct": 32.71,
        },
    }


def main() -> None:
    out = {
        "_meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "generator": "Data_preproc/build_metrics_json.py",
            "rules": [
                "All numbers traceable to source path inside each section.",
                "Stage 1 threshold = 0.30; Stage 2 alert = 0.85 + sustained 3 chunks.",
                "results/lofo_all_families.json is DEPRECATED v290 — do not use.",
            ],
        },
        "lofo_stage1": collect_lofo(),
        "final_model_test_split": collect_final_model(),
        "latency_cpu": collect_latency(),
        "stage2_f1_per_family": collect_stage2_f1(),
        "class_imbalance": collect_imbalance(),
        "noise_filter": collect_noise_filter(),
    }
    out_path = RESULTS / "metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"  LOFO completed: {len(out['lofo_stage1']['completed_families'])}/14, missing: {out['lofo_stage1']['missing_families']}")
    print(f"  LOFO mean AUC: {out['lofo_stage1']['aggregate'].get('mean_AUC')}")
    print(f"  Final model AUC (test split): {out['final_model_test_split']['AUC']:.4f}")
    print(f"  CPU median latency: {out['latency_cpu']['median_ms']} ms")


if __name__ == "__main__":
    main()
