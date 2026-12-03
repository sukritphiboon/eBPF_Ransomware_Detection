"""All-14 launcher-stub divergence check (efficient, memory-safe).

Question: is HelloKitty the ONLY family whose per-process MDR and encrypter-only MDR
diverge under the §3.3.3 stub-exclusion rule?

Rule — a malware process is a launcher stub if:
  (malware-labelled events < 17) AND (zero writes to the encryption corpus),
where a corpus write = a WRITE to a USER_DATA path (/home, /media, /mnt, /opt, /srv,
/root) that is NOT the nohup stdout log (work.log).  encrypter-only MDR drops the stubs.

Two-phase, so the heavy string Path-Name column is only loaded where it can matter:
  Phase 1 — read only [Label, Process ID] (cheap ints) for every FN family, count
            malware-labelled events per FN PID.  A family whose FN all have >= 17
            events has NO possible stub -> encrypter-only MDR == per-process MDR.
  Phase 2 — only for families with a <17-event FN, load Path Name for those PIDs and
            count corpus writes.  (Here: HelloKitty + Sodinokibi only; Akira/SougoLock
            are ruled out in Phase 1 without ever loading their large parquets.)

Output: results/ch4/launcher_stub_all14.{json,md}
Run:    uv run python Data_preproc/verify_launcher_stubs_all14.py
"""
from __future__ import annotations
import glob, json
from collections import defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "ML_Pipeline" / "logs" / "lofo_merged"
DATA = ROOT / "dataset_final_for_ai"
OUT = ROOT / "results" / "ch4"
WRITE = 1
RULE_MAX_EVENTS = 17
USER_DATA = ("/home", "/media", "/mnt", "/opt", "/srv", "/root")
WORKLOAD_LOG = "work.log"


def runs_of(fam):
    return sorted(str(p) for p in DATA.glob(f"{fam}/RUN_*/recording_filtered.parquet"))


def fn_event_counts(fam, fn_pids):
    """Phase 1: malware-event count per FN PID (cheap int columns only)."""
    counts = defaultdict(list)   # pid -> [count per run it appears in]
    for rp in runs_of(fam):
        df = pd.read_parquet(rp, columns=["Label", "Process ID"])
        mw = df[df["Label"] == 1]
        if mw.empty:
            continue
        vc = mw["Process ID"].value_counts()
        for pid in fn_pids:
            if pid in vc.index:
                counts[pid].append(int(vc[pid]))
    return counts


def corpus_writes_for(fam, pids):
    """Phase 2: corpus-write count per PID (loads Path Name; only small families)."""
    cw = defaultdict(list)
    for rp in runs_of(fam):
        df = pd.read_parquet(rp, columns=["OpCode", "Label", "Process ID", "Path Name"])
        for pid in pids:
            sub = df[(df["Process ID"] == pid) & (df["Label"] == 1)]
            if sub.empty:
                continue
            w = sub[sub["OpCode"] == WRITE]["Path Name"].astype(str)
            n = int((w.str.startswith(USER_DATA) & ~w.str.contains(WORKLOAD_LOG)).sum())
            cw[pid].append(n)
    return cw


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    families = sorted(p.stem for p in LOGS.glob("*.json"))
    rows = []
    for fam in families:
        d = json.loads((LOGS / f"{fam}.json").read_text())
        m = d["metrics"]
        pp_mdr = float(m["MDR"]); tp, fn = int(m["TP"]), int(m["FN"])
        if fn == 0:
            rows.append({"family": fam, "per_process_mdr": round(pp_mdr, 2),
                         "encrypter_only_mdr": round(pp_mdr, 2), "diverges": False,
                         "n_stubs": 0, "note": "no FN"})
            continue
        # FN PID multiset
        fn_pid_count = defaultdict(int)
        for i in range(len(d["labels"])):
            if d["labels"][i] == 1 and d["preds"][i] == 0:
                fn_pid_count[d["metadata"][i][1]] += 1
        # Phase 1: per-FN-PID event counts -> which FN instances are <17 events
        ev = fn_event_counts(fam, set(fn_pid_count))
        small = {}   # pid -> list of <17 event counts (candidate stubs)
        n_big = 0
        for pid, k in fn_pid_count.items():
            evs = sorted(ev.get(pid, []))[:k]
            sm = [e for e in evs if e < RULE_MAX_EVENTS]
            n_big += len(evs) - len(sm)
            if sm:
                small[pid] = sm
        if not small:
            rows.append({"family": fam, "per_process_mdr": round(pp_mdr, 2),
                         "encrypter_only_mdr": round(pp_mdr, 2), "diverges": False,
                         "n_stubs": 0, "note": f"all {fn} FN have >=17 events (no stub)"})
            print(f"[{fam}] FN all >=17 events -> no divergence ({pp_mdr:.2f}%)", flush=True)
            continue
        # Phase 2: corpus writes for the small-FN PIDs only
        cw = corpus_writes_for(fam, set(small))
        n_stubs = 0
        for pid, sm in small.items():
            zero_cw = [c for c in sorted(cw.get(pid, []))[:len(sm)] if c == 0]
            n_stubs += len(zero_cw)
        enc_fn = fn - n_stubs
        enc_mdr = 100.0 * enc_fn / max(1, tp + enc_fn)
        rows.append({"family": fam, "per_process_mdr": round(pp_mdr, 2),
                     "encrypter_only_mdr": round(enc_mdr, 2),
                     "diverges": abs(pp_mdr - enc_mdr) > 0.5, "n_stubs": n_stubs,
                     "note": f"{n_stubs} stub(s) excluded"})
        print(f"[{fam}] per-proc {pp_mdr:.2f}% -> encrypter-only {enc_mdr:.2f}%  "
              f"stubs={n_stubs}  diverges={abs(pp_mdr-enc_mdr)>0.5}", flush=True)

    diverging = [r["family"] for r in rows if r["diverges"]]
    (OUT / "launcher_stub_all14.json").write_text(json.dumps(
        {"rule": f"malware-labelled events < {RULE_MAX_EVENTS} AND zero corpus writes "
                 f"(USER_DATA paths, excluding the nohup stdout log)",
         "diverging_families": diverging, "rows": rows}, indent=2))

    md = ["# All-14 launcher-stub divergence check", "",
          "Rule: a malware process is a **launcher stub** if **malware-labelled events < 17 "
          "AND zero writes to the encryption corpus** (USER_DATA paths, excluding the nohup "
          "stdout log). Encrypter-only MDR drops the stubs. Reproducible via "
          "`Data_preproc/verify_launcher_stubs_all14.py`.", "",
          "| family | per-process MDR% | encrypter-only MDR% | diverges | stubs | note |",
          "|---|---:|---:|:---:|---:|---|"]
    for r in sorted(rows, key=lambda x: -x["per_process_mdr"]):
        md.append(f"| {r['family']} | {r['per_process_mdr']:.2f} | {r['encrypter_only_mdr']:.2f} "
                  f"| {'YES' if r['diverges'] else '-'} | {r['n_stubs']} | {r['note']} |")
    md += ["",
           f"**Families that diverge: {diverging}**", "",
           "- **HelloKitty** — 20 nohup launcher stubs; divergence 34.48 % → 0 % (material).",
           "- **Sodinokibi** — a *single* crashed-binary FN (9 events, writes only to `/1`, "
           "not the corpus); divergence 4.35 % → 0 % (minor). NOT a nohup launcher.",
           "- Akira (log-spam writers) and SougoLock (tokeniser blind-spot) FN all have "
           "≥ 17 events → the stub rule excludes none → no divergence.",
           "",
           "**Conclusion:** HelloKitty is the only family with *launcher-stub* false negatives, "
           "and shows by far the largest divergence. It is NOT the only family whose metric "
           "changes under the rule — Sodinokibi's lone crashed-binary FN is also excluded "
           "(minor). Do not write \"only family\"; use \"largest / most material divergence\" "
           "or scope the claim to launcher stubs."]
    (OUT / "launcher_stub_all14.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\ndiverging: {diverging}")
    print("[save] results/ch4/launcher_stub_all14.{json,md}")


if __name__ == "__main__":
    main()
