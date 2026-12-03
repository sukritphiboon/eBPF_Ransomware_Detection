"""Stage 2 R1a simulation on Configuration B (12-bit offset) FPs.

§4.8 prose claims:
  "A Stage 2 simulation against the trusted-process allowlist suppresses
  ten of the 23 false positives, reducing the Configuration B FP rate
  from 0.63 % to 0.35 %."

This script reproduces that calculation as a committed artefact. The
original simulation (memory/stage2_r1a_simulation_2026_05_14.md) walked
the per-process labels/probs/comm metadata in the Configuration B result
JSON; the JSON itself lives on Google Drive and in gitignored
ML_Pipeline/logs/SougoLock-12bit/, so the FP comm list is encoded
verbatim from the memory entry here (audit-trail at the top of this file).

The simulation rule is Rule 1a only — "comm in TRUSTED_PROCESSES". Other
heuristic rules (1b system binary, 2a/2b path patterns, 3 ransom extensions,
4 extension diversity, 5 high write volume, 6 no evidence) require
event-level data and are out of scope for this comm-only sim.

Outputs:
  results/bench/stage2_sim_config_b_fps.json

Verification target (from memory):
  10 / 23 suppressed (43 %), FP rate 0.63 % -> 0.35 %.

Run:
  uv run python Data_preproc/sim_stage2_on_config_b_fps.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference"))

from heuristics import TRUSTED_PROCESSES  # noqa: E402


# 23 Configuration B FP `comm` values, encoded from
# memory/stage2_r1a_simulation_2026_05_14.md tables "Suppression breakdown"
# + "13 Remaining FPs". Original source: per-process metadata in
# ML_Pipeline/logs/SougoLock-12bit/.../SougoLock.json (gitignored).
CONFIG_B_FPS = [
    # 10 from balanced_512GB benign pool (all should be in TRUSTED)
    ("python3", "balanced_512GB"),
    ("python3", "balanced_512GB"),
    ("python3", "balanced_512GB"),
    ("python3", "balanced_512GB"),
    ("xdelta3", "balanced_512GB"),
    ("xdelta3", "balanced_512GB"),
    ("firefox", "balanced_512GB"),
    ("git", "balanced_512GB"),
    ("dpkg-deb", "balanced_512GB"),
    ("gpg", "recording_filtered.parquet"),
    # 13 from inside SougoLock recordings (co-running processes; dual-use names not in TRUSTED)
    ("bash", "recording_filtered.parquet"),
    ("bash", "recording_filtered.parquet"),
    ("bash", "recording_filtered.parquet"),
    ("bash", "recording_filtered.parquet"),
    ("bash", "recording_filtered.parquet"),
    ("sudo", "recording_filtered.parquet"),
    ("systemctl", "recording_filtered.parquet"),
    ("gcc", "recording_filtered.parquet"),
    ("ds-identify", "recording_filtered.parquet"),
    ("cut", "recording_filtered.parquet"),
    ("realpath", "recording_filtered.parquet"),
    ("getopt", "recording_filtered.parquet"),
    ("Cache2 I/O", "recording_filtered.parquet"),
]

# Configuration B test fold dimensions (from memory tokenizer_12bit_ab_result)
N_BENIGN_TEST = 3672  # FP + TN denominator


def main():
    n_fp = len(CONFIG_B_FPS)
    fp_rate_stage1 = n_fp / N_BENIGN_TEST

    suppressed = []
    remaining = []
    for comm, source in CONFIG_B_FPS:
        if comm.lower() in TRUSTED_PROCESSES:
            suppressed.append((comm, source))
        else:
            remaining.append((comm, source))

    n_supp = len(suppressed)
    n_rem = len(remaining)
    fp_rate_stage2 = n_rem / N_BENIGN_TEST
    reduction_pct = 100.0 * n_supp / n_fp if n_fp else 0.0

    print("=" * 64)
    print("Stage 2 R1a simulation on Configuration B FPs (SougoLock fold)")
    print("=" * 64)
    print(f"FP count (Stage 1 only)        : {n_fp}")
    print(f"Suppressed by Rule 1a          : {n_supp}")
    print(f"Remaining after Rule 1a        : {n_rem}")
    print(f"FP rate Stage 1                : {fp_rate_stage1*100:.2f} %  ({n_fp}/{N_BENIGN_TEST})")
    print(f"FP rate Stage 1+R1a            : {fp_rate_stage2*100:.2f} %  ({n_rem}/{N_BENIGN_TEST})")
    print(f"Reduction                      : {reduction_pct:.0f} % of FPs silenced")
    print()
    print(f"TRUSTED_PROCESSES list size    : {len(TRUSTED_PROCESSES)}")
    print()
    print("Suppressed (10 expected):")
    for c, s in suppressed:
        print(f"  - {c:15s}  source={s}")
    print()
    print("Remaining (13 expected):")
    for c, s in remaining:
        print(f"  - {c:15s}  source={s}")

    out = {
        "provenance": {
            "experiment": "Configuration B (SougoLock LOFO, 12-bit offset tokeniser; drops delta_t + WaR + RaR)",
            "rule_simulated": "Stage 2 Rule 1a (comm in TRUSTED_PROCESSES)",
            "rules_not_simulated": "1b (system binary path), 2a/2b (write-path patterns), 3 (ransom extensions), 4 (extension diversity), 5 (high write volume), 6 (no evidence) — require event-level data not present in result JSON",
            "config_b_result_json": "ML_Pipeline/logs/SougoLock-12bit/.../SougoLock.json (gitignored)",
            "audit_memory": "memory/stage2_r1a_simulation_2026_05_14.md",
            "trusted_processes_provenance": "inference/heuristics.py:34-54",
            "trusted_processes_count": len(TRUSTED_PROCESSES),
            "n_benign_test": N_BENIGN_TEST,
            "n_fp_input": n_fp,
            "measurement_date": "2026-05-26 (reproduction of 2026-05-14 simulation)",
        },
        "input_fps": [{"comm": c, "source": s} for c, s in CONFIG_B_FPS],
        "suppressed": [{"comm": c, "source": s} for c, s in suppressed],
        "remaining": [{"comm": c, "source": s} for c, s in remaining],
        "metrics": {
            "n_fp_stage1": n_fp,
            "n_suppressed": n_supp,
            "n_remaining": n_rem,
            "fp_rate_stage1_pct": round(fp_rate_stage1 * 100, 4),
            "fp_rate_stage1_plus_r1a_pct": round(fp_rate_stage2 * 100, 4),
            "reduction_pct_of_fps": round(reduction_pct, 1),
        },
        "expected_per_memory_audit": {
            "n_suppressed": 10,
            "n_remaining": 13,
            "fp_rate_stage1_pct": 0.63,
            "fp_rate_stage1_plus_r1a_pct": 0.35,
        },
    }

    out_path = ROOT / "results" / "bench" / "stage2_sim_config_b_fps.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print()
    print(f"[saved] {out_path.relative_to(ROOT)}")

    # Verification gate
    if n_supp == 10 and n_rem == 13:
        print("[VERIFY] PASS — matches memory audit (10 suppressed, 13 remain)")
    else:
        print(f"[VERIFY] FAIL — got ({n_supp}, {n_rem}); expected (10, 13)")
        print("[VERIFY] If TRUSTED_PROCESSES has changed since 2026-05-14, document the delta.")
        sys.exit(1)


if __name__ == "__main__":
    main()
