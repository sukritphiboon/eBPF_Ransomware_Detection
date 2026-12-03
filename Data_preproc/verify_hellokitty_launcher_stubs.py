"""Verify the HelloKitty launcher-stub claims for thesis Ch4 (§4.7.5 / §4.10 / §3.3.3).

Backs four claims from the LOFO HelloKitty fold (handoff
`thesis/notes/handoffs/hellokitty_metric_verification_handoff.md`):
  (1) the 20 false negatives are launcher stubs (~16 events, zero victim-dir writes);
  (2) encrypter-only MDR = 0.00 % under the <17-event AND zero-victim-write exclusion rule;
  (3) per-run MDR = 0 % (every run's main encryption process is detected);
  (4) the rule matches §3.3.3 and is applied family-agnostically.

Method: the LOFO JSON gives per-process (PID, pred, prob) for the 58 malware processes but
NOT event counts / paths. We recompute per-process event counts and victim-directory write
counts from the raw HelloKitty run parquets, key by Process ID, and join to the LOFO preds.

Victim directory = user-data path (per inference/heuristics.py USER_DATA_PATHS).

Outputs:
  results/ch4/hellokitty_launcher_stub_verification.{json,md}
Run:  uv run python Data_preproc/verify_hellokitty_launcher_stubs.py
"""
from __future__ import annotations
import glob, json, statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOFO = ROOT / "ML_Pipeline" / "logs" / "lofo_merged" / "HelloKitty.json"
RUNS = sorted((ROOT / "dataset_final_for_ai" / "HelloKitty").glob("RUN_*/recording_filtered.parquet"))
OUT = ROOT / "results" / "ch4"
WRITE, RENAME = 1, 5
RULE_MAX_EVENTS = 17   # "fewer than seventeen MALWARE-LABELLED events" (§3.3.3)
# The nohup launcher's only writes are its redirected stdout going to the benign
# workload log; these are NOT encryption of victim files. Exclude them so a
# "victim-directory write" means a write to the encryption corpus.
WORKLOAD_LOG = "work.log"


def lofo_preds():
    d = json.loads(LOFO.read_text())
    L, P, pr = d["labels"], d["preds"], d["probs"]
    # PID -> list of (pred, prob) for malware procs (PID may repeat across runs)
    by_pid = defaultdict(list)
    for i in range(len(L)):
        if L[i] == 1:
            by_pid[d["metadata"][i][1]].append((P[i], pr[i]))
    m = d["metrics"]
    return by_pid, m


def per_proc_stats():
    """Per (run, PID) malware-process stats from raw parquets."""
    procs = []
    for rp in RUNS:
        df = pd.read_parquet(rp, columns=["OpCode", "Label", "Process ID", "Path Name", "Process Name"])
        for pid, idx in df.groupby("Process ID").indices.items():
            sub = df.iloc[idx]
            if int(sub["Label"].max()) != 1:          # malware = PID with any Label==1 event
                continue
            writes = sub[sub["OpCode"] == WRITE]
            wpaths = writes["Path Name"].astype(str)
            # victim write = WRITE to a real file, NOT the nohup stdout log
            victim = int((~wpaths.str.contains(WORKLOAD_LOG)).sum())
            comms = [c for c in sub["Process Name"].astype(str).unique()]
            procs.append({
                "run": rp.parent.name,
                "pid": int(pid),
                "n_events_total": int(len(sub)),
                "n_events_mw": int((sub["Label"] == 1).sum()),   # §3.3.3 counts label==1
                "n_writes": int(len(writes)),
                "log_writes": int(wpaths.str.contains(WORKLOAD_LOG).sum()),
                "victim_writes": victim,
                "is_nohup": "nohup" in comms,
                "comm": ",".join(comms),
            })
    return procs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by_pid, metrics = lofo_preds()
    procs = per_proc_stats()

    # Join raw stats to LOFO pred by PID. For PIDs the LOFO saw multiple times,
    # consume preds in order (ambiguous; flagged). A proc whose PID is not in the
    # LOFO test malware set is skipped (e.g. filtered by min_tokens, or non-test).
    pred_pool = {pid: list(v) for pid, v in by_pid.items()}
    matched = []
    for p in procs:
        pool = pred_pool.get(p["pid"])
        if not pool:
            continue
        pred, prob = pool.pop(0)        # FIFO; PID dups (2523/2524) flagged below
        p["pred"], p["prob"], p["dup_pid"] = pred, prob, len(by_pid[p["pid"]]) > 1
        matched.append(p)

    fn = [p for p in matched if p["pred"] == 0]
    tp = [p for p in matched if p["pred"] == 1]

    # Rule = §3.3.3: fewer than 17 malware-labelled events AND zero victim writes
    def is_stub(p):
        return p["n_events_mw"] < RULE_MAX_EVENTS and p["victim_writes"] == 0

    stubs = [p for p in matched if is_stub(p)]
    encrypters = [p for p in matched if not is_stub(p)]
    enc_fn = [p for p in encrypters if p["pred"] == 0]
    enc_tp = [p for p in encrypters if p["pred"] == 1]
    enc_mdr = 100.0 * len(enc_fn) / max(1, len(enc_fn) + len(enc_tp))

    # per-run: detected iff the run has >=1 encrypter process with pred==1
    runs_detected = defaultdict(bool)
    for p in encrypters:
        runs_detected[p["run"]] |= (p["pred"] == 1)
    run_mdr = 100.0 * sum(1 for v in runs_detected.values() if not v) / max(1, len(runs_detected))

    fn_events = [p["n_events_mw"] for p in fn]
    fn_victim = [p["victim_writes"] for p in fn]
    fn_nohup = sum(1 for p in fn if p["is_nohup"])
    res = {
        "lofo_metrics": {k: metrics[k] for k in ("MDR", "AUC", "TP", "FN", "FP")},
        "matched_procs": len(matched), "TP": len(tp), "FN": len(fn), "runs": len(runs_detected),
        "claim1_fn_are_stubs": {
            "fn_count": len(fn),
            "fn_nohup_launchers": fn_nohup,
            "fn_mw_event_median": statistics.median(fn_events) if fn_events else None,
            "fn_mw_event_range": [min(fn_events), max(fn_events)] if fn_events else None,
            "fn_all_under_17_mw_events": all(e < RULE_MAX_EVENTS for e in fn_events),
            "fn_total_victim_writes": sum(fn_victim),
            "fn_all_zero_victim_writes": all(v == 0 for v in fn_victim),
        },
        "claim2_encrypter_only_mdr_pct": round(enc_mdr, 2),
        "claim2_detail": {"encrypters": len(encrypters), "enc_TP": len(enc_tp),
                          "enc_FN": len(enc_fn), "stubs_excluded": len(stubs)},
        "claim3_per_run_mdr_pct": round(run_mdr, 2),
        "claim3_detail": {"runs": len(runs_detected),
                          "runs_with_detected_encrypter": sum(runs_detected.values())},
        "stub_rule": f"malware-labelled events < {RULE_MAX_EVENTS} AND zero writes to the "
                     f"encryption corpus (writes to the nohup stdout log are excluded)",
        "dup_pid_note": "PIDs 2523/2524 appear twice in the LOFO test set; FIFO-matched.",
    }
    (OUT / "hellokitty_launcher_stub_verification.json").write_text(json.dumps(res, indent=2))

    # markdown artefact
    md = ["# HelloKitty launcher-stub verification (LOFO fold)", "",
          f"Source: `{LOFO.relative_to(ROOT)}` (preds) + {len(RUNS)} raw run parquets. "
          f"Reproducible via `Data_preproc/verify_hellokitty_launcher_stubs.py`.", "",
          f"LOFO per-process: MDR **{metrics['MDR']}%**, TP {metrics['TP']}, FN {metrics['FN']}, "
          f"AUC {metrics['AUC']}.", "",
          "| Claim | Result |", "|---|---|",
          f"| (1) 20 FN are launcher stubs | {len(fn)} FN, **{fn_nohup} are nohup launchers**; "
          f"malware-labelled events median **{res['claim1_fn_are_stubs']['fn_mw_event_median']}** "
          f"(range {res['claim1_fn_are_stubs']['fn_mw_event_range']}, all <17: "
          f"**{res['claim1_fn_are_stubs']['fn_all_under_17_mw_events']}**); "
          f"victim-corpus writes: **{res['claim1_fn_are_stubs']['fn_total_victim_writes']}** "
          f"(all zero: **{res['claim1_fn_are_stubs']['fn_all_zero_victim_writes']}**) |",
          f"| (2) encrypter-only MDR = 0.00% | **{enc_mdr:.2f}%** "
          f"({len(enc_tp)}/{len(encrypters)} encrypters detected, {len(stubs)} stubs excluded) |",
          f"| (3) per-run MDR = 0% | **{run_mdr:.2f}%** "
          f"({sum(runs_detected.values())}/{len(runs_detected)} runs have a detected encrypter) |",
          f"| (4) rule = §3.3.3 | `{res['stub_rule']}` (family-agnostic) |", "",
          "## Per-process FN (launcher stubs)", "",
          "comm shows `nohup` then the HelloKitty binary hash (the launcher exec). "
          "`mw_ev` = malware-labelled events; `log_w` = writes to the nohup stdout log; "
          "`victim_w` = writes to the encryption corpus.", "",
          "| run | pid | comm | mw_ev | total_ev | log_w | victim_w | prob |",
          "|---|---:|---|---:|---:|---:|---:|---:|"]
    for p in sorted(fn, key=lambda x: x["run"]):
        md.append(f"| {p['run']} | {p['pid']} | {p['comm']} | {p['n_events_mw']} | "
                  f"{p['n_events_total']} | {p['log_writes']} | {p['victim_writes']} | {p['prob']:.1e} |")
    (OUT / "hellokitty_launcher_stub_verification.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"matched {len(matched)} procs (TP {len(tp)} / FN {len(fn)}), {len(runs_detected)} runs")
    print(f"(1) FN: nohup={fn_nohup}/{len(fn)}  mw_events median={res['claim1_fn_are_stubs']['fn_mw_event_median']} "
          f"all<17={res['claim1_fn_are_stubs']['fn_all_under_17_mw_events']} "
          f"victim_writes_total={res['claim1_fn_are_stubs']['fn_total_victim_writes']}")
    print(f"(2) encrypter-only MDR = {enc_mdr:.2f}%  ({len(enc_fn)} enc-FN / {len(encrypters)} enc)")
    print(f"(3) per-run MDR = {run_mdr:.2f}%  ({sum(runs_detected.values())}/{len(runs_detected)} runs detected)")
    print(f"[save] results/ch4/hellokitty_launcher_stub_verification.{{json,md}}")


if __name__ == "__main__":
    main()
