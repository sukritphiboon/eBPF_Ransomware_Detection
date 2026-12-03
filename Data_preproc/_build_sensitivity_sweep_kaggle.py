"""Builder for LOFO_sensitivity_sweep_Kaggle.ipynb.

Generates a Kaggle notebook that runs the Appendix D.2.4 sensitivity sweep
via CONFIG OVERRIDE ONLY (no pipeline-internal change, SEED=42 fixed):

  posw5       : pos_weight cap = 5   on Akira + HelloKitty (the only 2 folds
                the cap clips; the other 12 are provably identical to baseline)
  benign2000  : max_benign_procs = 2000  on all 14 folds
  benign10000 : max_benign_procs = 10000 on all 14 folds

NOT included (needs a design decision on the stratification key first):
  stratified benign split — see thesis/notes/handoffs/sensitivity_D24_RESPONSE.md

Key efficiency: pos_weight and max_benign do NOT change tokenisation, so every
sweep config REUSES the baseline tokenize cache (tokenize_cache_merged). No
re-tokenisation per config.

Run:
  uv run python Data_preproc/_build_sensitivity_sweep_kaggle.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "ML_Pipeline" / "training" / "thesis_main" / "LOFO_sensitivity_sweep_Kaggle.ipynb"

PIN = "d9fbfe8"  # feat(lofo): --pos-weight-max CLI flag for D.2.4 sensitivity sweep

ALL_FAMILIES = [
    "Akira", "Bert", "BlackBasta", "Guunra", "HelloKitty", "IceFire",
    "Lockbit", "Monti", "Nitrogen", "RAWorld", "RansomEXX", "Royal",
    "Sodinokibi", "SougoLock",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = []

CELLS.append(md(
    "# LOFO Sensitivity Sweep (Appendix D.2.4)\n"
    "\n"
    "Config-override sweep over training hyperparameters. **No pipeline-internal "
    "change, SEED = 42 fixed.** Pinned to a specific commit.\n"
    "\n"
    "| Config | Override | Folds |\n"
    "|---|---|---|\n"
    "| `posw5` | `--pos-weight-max 5` | Akira, HelloKitty (only folds the cap clips) |\n"
    "| `benign2000` | `--max-benign 2000` | all 14 |\n"
    "| `benign10000` | `--max-benign 10000` | all 14 |\n"
    "\n"
    "**Run order / multi-account split:** set `SWEEP_FILTER` in Cell 5 to one of "
    "`posw5` / `benign2000` / `benign10000` / `all`. Each config is independent and "
    "resume-safe, so the three configs can run on three Kaggle accounts in parallel, "
    "or sequentially across Save Versions on one account.\n"
    "\n"
    "**Efficiency:** pos_weight and max_benign do not change tokenisation, so every "
    "config reuses the baseline `tokenize_cache_merged` (no re-tokenisation).\n"
    "\n"
    "**2× GPU:** Cell 5 runs two folds concurrently (one per T4) and shows a live "
    "in-place dashboard (refreshes in place via `clear_output`, no line spam). Set "
    "`GPUS = ['0']` for single-GPU. Resume-safe: folds with an existing result JSON "
    "are skipped."
))

# Cell 1 — clone + pin + smoke check
CELLS.append(code(
    "import os\n"
    f"PIN = '{PIN}'  # --pos-weight-max CLI flag commit\n"
    "\n"
    "try:\n"
    "    from kaggle_secrets import UserSecretsClient\n"
    "    _tok = UserSecretsClient().get_secret('github')\n"
    "    with open('/root/.netrc', 'w') as _f:\n"
    "        _f.write(f'machine github.com\\nlogin sukritphiboon\\npassword {_tok}\\n')\n"
    "    os.chmod('/root/.netrc', 0o600)\n"
    "    print('[auth] github token loaded')\n"
    "except Exception as _e:\n"
    "    print(f'[auth] no token ({type(_e).__name__}); public clone')\n"
    "\n"
    "REPO = 'https://github.com/sukritphiboon/MyProject.git'\n"
    "os.chdir('/kaggle/working')\n"
    "if not os.path.isdir('MyProject'):\n"
    "    !git clone --quiet $REPO\n"
    "os.chdir('/kaggle/working/MyProject')\n"
    "!git fetch --quiet origin\n"
    "!git checkout --quiet {PIN}\n"
    "!git log -1 --format='%h %s'\n"
    "\n"
    "import subprocess\n"
    "r = subprocess.run(['grep', '-c', 'pos-weight-max',\n"
    "                    'ML_Pipeline/training/lofo_run_family.py'],\n"
    "                   capture_output=True, text=True)\n"
    "assert int(r.stdout.strip()) >= 1, (\n"
    "    f'--pos-weight-max CLI flag missing in pinned commit: {r.stdout.strip()}')\n"
    "print('[smoke] --pos-weight-max flag present in pinned commit')"
))

# Cell 2 — deps
CELLS.append(code("!pip install -q fastparquet psutil tqdm"))

# Cell 3 — locate dataset
CELLS.append(code(
    "import os, glob\n"
    "\n"
    "def _locate(needle, family='Akira'):\n"
    "    hits = glob.glob(f'/kaggle/input/**/{needle}/**/{family}', recursive=True)\n"
    "    return os.path.dirname(hits[0]) if hits else None\n"
    "\n"
    "MERGED = _locate('ransomware-ebpf-io-dataset-v478')\n"
    "assert MERGED, 'Attach dataset: brokenin/ransomware-ebpf-io-dataset-v478 as Input.'\n"
    "assert os.path.isdir(os.path.join(MERGED, 'Akira')), f'missing Akira under: {MERGED}'\n"
    "print('dataset root:', MERGED)"
))

# Cell 4 — restore prior sweep outputs + shared baseline tokenize cache
CELLS.append(code(
    "import shutil, glob as g, os as o\n"
    "\n"
    "WORK = '/kaggle/working'\n"
    "OUT = f'{WORK}/sensitivity_sweep'           # posw5/ benign2000/ benign10000/ subdirs\n"
    "CACHE = f'{WORK}/tokenize_cache_merged'      # SHARED baseline cache (reused by all configs)\n"
    "o.makedirs(OUT, exist_ok=True)\n"
    "o.makedirs(CACHE, exist_ok=True)\n"
    "for sub in ['posw5', 'benign2000', 'benign10000']:\n"
    "    o.makedirs(f'{OUT}/{sub}', exist_ok=True)\n"
    "    o.makedirs(f'{OUT}/{sub}/ckpt', exist_ok=True)\n"
    "\n"
    "rj = rc = rcache = 0\n"
    "# Resume prior sweep JSON + ckpts from earlier sessions\n"
    "for f in g.glob('/kaggle/input/**/sensitivity_sweep/**/*.json', recursive=True):\n"
    "    rel = f.split('sensitivity_sweep/', 1)[1]\n"
    "    dst = o.path.join(OUT, rel)\n"
    "    o.makedirs(o.path.dirname(dst), exist_ok=True)\n"
    "    if not o.path.exists(dst):\n"
    "        shutil.copy2(f, dst); rj += 1\n"
    "for f in g.glob('/kaggle/input/**/sensitivity_sweep/**/ckpt/*.pth', recursive=True):\n"
    "    rel = f.split('sensitivity_sweep/', 1)[1]\n"
    "    dst = o.path.join(OUT, rel)\n"
    "    o.makedirs(o.path.dirname(dst), exist_ok=True)\n"
    "    if not o.path.exists(dst):\n"
    "        shutil.copy2(f, dst); rc += 1\n"
    "# Restore baseline tokenize cache (reused — pos_weight/max_benign don't change tokens)\n"
    "for f in g.glob('/kaggle/input/**/tokenize_cache_merged/*.pt', recursive=True):\n"
    "    dst = o.path.join(CACHE, o.path.basename(f))\n"
    "    if not o.path.exists(dst):\n"
    "        shutil.copy2(f, dst); rcache += 1\n"
    "print(f'[restore] {rj} JSON / {rc} ckpt / {rcache} cache file(s)')"
))

# Cell 5 — the sweep plan + 2-GPU parallel runner with in-place dashboard
fam_list = json.dumps(ALL_FAMILIES)
CELL5 = '''import subprocess, time, os
from pathlib import Path
from IPython.display import clear_output

# ── CONFIG ───────────────────────────────────────────────────────────────
SWEEP_FILTER = 'all'   # 'posw5' | 'benign2000' | 'benign10000' | 'all'
GPUS = ['0', '1']      # 2x T4 — one fold per GPU, run concurrently
POLL_SEC = 30          # dashboard refresh interval
# ─────────────────────────────────────────────────────────────────────────

ALL_FAMILIES = %s

# Sweep plan: (config_name, family, extra_flags)
# posw5 clips only Akira + HelloKitty; the other 12 folds are provably
# identical to baseline (cap non-binding) so we do NOT waste GPU on them.
PLAN = []
for fam in ['Akira', 'HelloKitty']:
    PLAN.append(('posw5', fam, ['--pos-weight-max', '5']))
for fam in ALL_FAMILIES:
    PLAN.append(('benign2000', fam, ['--max-benign', '2000']))
for fam in ALL_FAMILIES:
    PLAN.append(('benign10000', fam, ['--max-benign', '10000']))
if SWEEP_FILTER != 'all':
    PLAN = [p for p in PLAN if p[0] == SWEEP_FILTER]

WORK = '/kaggle/working'
OUT = f'{WORK}/sensitivity_sweep'
CACHE = f'{WORK}/tokenize_cache_merged'
base_env = os.environ.copy()
base_env['PYTHONUNBUFFERED'] = '1'

def last_bar(path):
    """Latest tqdm/status segment from a log (tqdm uses \\r -> split on it)."""
    try:
        txt = Path(path).read_text(errors='replace')
    except FileNotFoundError:
        return '(starting...)'
    chunk = txt.replace('\\r', '\\n').splitlines()
    for ln in reversed(chunk):
        s = ln.strip()
        if any(k in s for k in ('Epoch ', 'train:', 'eval:', 'load:', 'scan:',
                                '[PKG]', 'device=', 'RESULT', '[STOP]')):
            return s[-90:]
    return chunk[-1].strip()[-90:] if chunk else '(empty)'

def launch(gpu, item):
    name, fam, flags = item
    sub_out = f'{OUT}/{name}'
    os.makedirs(f'{sub_out}/ckpt', exist_ok=True)
    if os.path.exists(f'{sub_out}/{fam}.json'):
        return None  # already done
    log = f'{WORK}/sweep_{name}_{fam}.log'
    env = base_env.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    cmd = ['python', '-u', 'ML_Pipeline/training/lofo_run_family.py',
           '--family', fam, '--data-root', MERGED, '--out', sub_out,
           '--cache-dir', CACHE, '--resume', '--seed', '42'] + flags
    lf = open(log, 'wb')
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {'p': p, 'name': name, 'fam': fam, 'log': log, 't0': time.time(), 'lf': lf}

queue = list(PLAN); running = {}; done = []
t_start = time.time()
while queue or running:
    # fill idle GPUs
    for gpu in GPUS:
        while gpu not in running and queue:
            item = queue.pop(0)
            w = launch(gpu, item)
            if w is None:
                done.append((item[0], item[1], 'skip')); continue
            running[gpu] = w; break
    # in-place dashboard (clear_output replaces the cell output each poll)
    clear_output(wait=True)
    print(f'== Sensitivity sweep | {SWEEP_FILTER} | {len(GPUS)}x T4 | '
          f'elapsed {(time.time()-t_start)/60:.1f}m ==')
    for gpu in GPUS:
        if gpu in running:
            w = running[gpu]
            print(f' GPU{gpu} > {w["name"]}/{w["fam"]:11s} '
                  f't+{(time.time()-w["t0"])/60:4.1f}m  {last_bar(w["log"])}')
        else:
            print(f' GPU{gpu} . idle')
    print(f' queue:{len(queue):2d}  running:{len(running)}  done:{len(done)}')
    # reap finished
    for gpu in list(running):
        if running[gpu]['p'].poll() is not None:
            w = running[gpu]; w['lf'].close()
            done.append((w['name'], w['fam'], f'rc={w["p"].returncode}'))
            del running[gpu]
    time.sleep(POLL_SEC)

clear_output(wait=True)
print(f'[ALL DONE] {len(done)} fold-runs | {(time.time()-t_start)/60:.1f} min')
for n, f, st in done:
    print(f'  {n}/{f}: {st}')
''' % fam_list
CELLS.append(code(CELL5))

# Cell 6 — aggregate sweep results into one JSON
CELLS.append(code(
    "import json, glob\n"
    "from pathlib import Path\n"
    "import numpy as np\n"
    "\n"
    "OUT = '/kaggle/working/sensitivity_sweep'\n"
    "BASELINE_DIR = '/kaggle/working/MyProject/ML_Pipeline/logs/lofo_merged'\n"
    "\n"
    "def load_metrics(d):\n"
    "    return {k: d.get('metrics', {}).get(k) for k in ['MDR', 'AUC', 'F1', 'FP', 'TN']}\n"
    "\n"
    "def fold_metrics(path):\n"
    "    d = json.loads(Path(path).read_text())\n"
    "    m = d.get('metrics', {})\n"
    "    fp, tn = m.get('FP'), m.get('TN')\n"
    "    fpr = (fp / (fp + tn) * 100) if (fp is not None and tn) else None\n"
    "    return {'MDR': m.get('MDR'), 'F1': m.get('F1'), 'FP_rate_pct': fpr}\n"
    "\n"
    "summary = {}\n"
    "for cfg in ['posw5', 'benign2000', 'benign10000']:\n"
    "    files = sorted(glob.glob(f'{OUT}/{cfg}/*.json'))\n"
    "    rows = {Path(f).stem: fold_metrics(f) for f in files}\n"
    "    mdrs = [v['MDR'] for v in rows.values() if v['MDR'] is not None]\n"
    "    f1s = [v['F1'] for v in rows.values() if v['F1'] is not None]\n"
    "    fprs = [v['FP_rate_pct'] for v in rows.values() if v['FP_rate_pct'] is not None]\n"
    "    summary[cfg] = {\n"
    "        'n_folds_done': len(rows),\n"
    "        'mean_MDR': round(float(np.mean(mdrs)), 4) if mdrs else None,\n"
    "        'mean_F1': round(float(np.mean(f1s)), 4) if f1s else None,\n"
    "        'mean_FP_rate_pct': round(float(np.mean(fprs)), 4) if fprs else None,\n"
    "        'per_fold': rows,\n"
    "    }\n"
    "    print(f'{cfg:14s} folds={len(rows):2d}  mean_MDR={summary[cfg][\"mean_MDR\"]}  '\n"
    "          f'mean_F1={summary[cfg][\"mean_F1\"]}  mean_FPR={summary[cfg][\"mean_FP_rate_pct\"]}')\n"
    "\n"
    "out_path = f'{OUT}/sensitivity_sweep_summary.json'\n"
    "Path(out_path).write_text(json.dumps(summary, indent=2))\n"
    "print(f'\\n[saved] {out_path}')\n"
    "print('Download this + the per-config JSONs, or Save Version, then send back to Code.')"
))

# Cell 7 — package for cross-account resume (tar at /kaggle/working root)
CELLS.append(code(
    "# Package outputs for cross-account resume / download.\n"
    "# (Save Version does NOT capture interactive /kaggle/working files unless\n"
    "#  tarred at root first — see memory kaggle_cross_account_resume_tarball.md)\n"
    "import subprocess\n"
    "subprocess.run(['tar', 'czf', '/kaggle/working/sensitivity_sweep_state.tar.gz',\n"
    "                '-C', '/kaggle/working', 'sensitivity_sweep'], check=False)\n"
    "!ls -la /kaggle/working/sensitivity_sweep_state.tar.gz\n"
    "!echo '--- summary ---'\n"
    "!cat /kaggle/working/sensitivity_sweep/sensitivity_sweep_summary.json 2>/dev/null | head -40"
))

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"[built] {OUT_NB.relative_to(ROOT)}  ({len(CELLS)} cells, pinned to {PIN})")


if __name__ == "__main__":
    pass
