"""Build Kaggle notebook for Ch4 sec.4.4 ablation "Without stateful hidden state".

Runs all 14 LOFO folds with --no-stateful, splitting work across 2x T4
GPUs via subprocess + CUDA_VISIBLE_DEVICES=0/1 (pattern from
memory/kaggle_multi_gpu_parallel.md).

Tokenizer is unchanged from baseline, so the existing
`tokenize_cache_merged/` cache is reused (no separate cache namespace).
Only the model loop changes (4 chunk-loop sites in lofo_pipeline.py),
which is gated by Config.stateful_hidden persisted into ckpt + JSON.

Outputs:
  /kaggle/working/lofo_no_stateful/<Family>.json   (14 files when done)
  /kaggle/working/lofo_no_stateful/ckpt/*.pth

Resume:
  --resume on lofo_run_family.py skips folds whose JSON is already
  schema-valid.  Mid-fold resume comes from ckpt under ckpt/.

Co-runs with baseline lofo_merged: separate --out dir keeps ckpts
isolated.
"""
import json

cells = []

# ---------- Cell 0: markdown ----------
cells.append({"cell_type": "markdown", "metadata": {}, "source": [
    "# LOFO ablation: Without stateful hidden state (14 folds, 2x T4)\n",
    "\n",
    "Tests Ch4 sec.4.4 hypothesis: *hidden state propagated across chunks within a process allows uLSTM to retain pre-encryption context*.\n",
    "\n",
    "Train + eval reset LSTM hidden to zeros at the start of EVERY chunk.\n",
    "Tokenizer, per-process gradient accumulation, streaming max-prob aggregation are unchanged.\n",
    "\n",
    "Setup:\n",
    "1. Accelerator: **GPU T4 x2** (NOT P100 - sm_60 dropped).\n",
    "2. Input dataset: `brokenin/ransomware-ebpf-io-dataset-v478` (merged tree, 14 families).\n",
    "3. Add-ons -> Secrets -> `github` (PAT for private repo clone).\n",
    "4. **Save Version -> Save & Run All (Commit)**.\n",
    "\n",
    "On timeout, re-run: cell 4 restores prior JSONs / ckpts / cache; `--resume` continues each fold from its last epoch.\n",
    "\n",
    "**Pin:** commit `23dbaa5` (`feat(ablation): --no-stateful flag for Ch4 sec.4.4`).\n",
]})

# ---------- Cell 1: clone + GitHub auth ----------
cells.append(r"""import os
PIN = '23dbaa5'  # feat(ablation): --no-stateful flag for Ch4 sec.4.4

try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("github")
    with open('/root/.netrc', 'w') as _f:
        _f.write(f'machine github.com\nlogin sukritphiboon\npassword {_tok}\n')
    os.chmod('/root/.netrc', 0o600)
    print('[auth] github token loaded from Kaggle Secrets')
except Exception as _e:
    print(f'[auth] no github token ({type(_e).__name__}); falling back to public')

REPO = 'https://github.com/sukritphiboon/MyProject.git'
os.chdir('/kaggle/working')
if not os.path.exists('/kaggle/working/MyProject'):
    !git clone --depth 30 $REPO
os.chdir('/kaggle/working/MyProject')
!git fetch --depth 30 origin master
!git checkout $PIN
!git rev-parse HEAD
""")

# ---------- Cell 2: pip ----------
cells.append("!pip install -q fastparquet psutil tqdm\n")

# ---------- Cell 3: locate dataset ----------
cells.append(r"""import os, glob

def _locate(needle, family='Akira'):
    hits = glob.glob(f'/kaggle/input/**/{needle}/**/{family}', recursive=True)
    return os.path.dirname(hits[0]) if hits else None

MERGED = _locate('ransomware-ebpf-io-dataset-v478')
assert MERGED, 'Attach dataset: brokenin/ransomware-ebpf-io-dataset-v478 as an Input.'
assert os.path.isdir(os.path.join(MERGED, 'Akira')), f'missing Akira under: {MERGED}'
print('dataset root:', MERGED)
!ls "$MERGED" | head
""")

# ---------- Cell 4: restore + pretokenize ----------
cells.append(r"""import shutil, glob as g, os as o

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_no_stateful'
CACHE = f'{WORK}/tokenize_cache_merged'  # SAME cache as baseline (tokenizer unchanged)

o.makedirs(OUT, exist_ok=True)
o.makedirs(f'{OUT}/ckpt', exist_ok=True)
o.makedirs(CACHE, exist_ok=True)

restored_json = restored_ckpt = restored_cache = 0

# Restore prior ablation JSONs / ckpts from earlier sessions
for f in g.glob('/kaggle/input/**/lofo_no_stateful/*.json', recursive=True):
    dst = o.path.join(OUT, o.path.basename(f))
    if not o.path.exists(dst):
        shutil.copy2(f, dst); restored_json += 1
for f in g.glob('/kaggle/input/**/lofo_no_stateful/ckpt/*.pth', recursive=True):
    dst = o.path.join(f'{OUT}/ckpt', o.path.basename(f))
    if not o.path.exists(dst):
        shutil.copy2(f, dst); restored_ckpt += 1

# Restore tokenizer cache (shared with baseline runs, symlink for speed)
for f in g.glob('/kaggle/input/**/tokenize_cache_merged/*.pt', recursive=True):
    dst = o.path.join(CACHE, o.path.basename(f))
    if not o.path.exists(dst):
        try: o.symlink(f, dst)
        except OSError: shutil.copy2(f, dst)
        restored_cache += 1

print(f'[restore] {restored_json} JSONs, {restored_ckpt} ckpts, {restored_cache} cache files')

# Pretokenize (skips files already cached, so cheap on resume)
!python -u ML_Pipeline/training/pretokenize.py \
    --data-root "$MERGED" \
    --cache-dir "$CACHE"
""")

# ---------- Cell 5: 2x T4 parallel runner (7+7) ----------
cells.append(r"""# 2x T4 parallel via subprocess + CUDA_VISIBLE_DEVICES.
# Each GPU runs 7 folds sequentially (single fold can't be split per
# memory/kaggle_multi_gpu_parallel.md - LSTM recurrence + per-process
# gradient accumulation are inherently sequential).
#
# Split chosen to roughly balance per-family runtime:
#   GPU 0: BlackBasta, Akira, RAWorld, Lockbit, IceFire, Bert, Guunra
#   GPU 1: Nitrogen, RansomEXX, HelloKitty, Royal, Sodinokibi, Monti, SougoLock
#
# Resume-friendly: --resume on lofo_run_family.py skips folds whose JSON
# already exists and is schema-valid.  Per-fold ckpts under ckpt/ resume
# mid-training.

import subprocess, time, os, sys

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_no_stateful'
CACHE = f'{WORK}/tokenize_cache_merged'

GPU0_FAMILIES = ['BlackBasta', 'Akira', 'RAWorld', 'Lockbit', 'IceFire', 'Bert', 'Guunra']
GPU1_FAMILIES = ['Nitrogen', 'RansomEXX', 'HelloKitty', 'Royal', 'Sodinokibi', 'Monti', 'SougoLock']

def launch_gpu(gpu_id, families, log_path):
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTHONUNBUFFERED'] = '1'
    log = open(log_path, 'wb')
    # Shell pipeline so all families run sequentially under one Popen.
    cmds = []
    for fam in families:
        cmds.append(
            f"echo '\\n========== GPU{gpu_id} -> {fam} =========='; "
            f"python -u ML_Pipeline/training/lofo_run_family.py "
            f"  --family {fam} "
            f"  --data-root \"{MERGED}\" "
            f"  --out \"{OUT}\" "
            f"  --cache-dir \"{CACHE}\" "
            f"  --no-stateful --resume --seed 42"
        )
    shell_cmd = ' && '.join(cmds)
    return subprocess.Popen(shell_cmd, shell=True, env=env,
                            stdout=log, stderr=subprocess.STDOUT)

t0 = time.time()
log0 = f'{WORK}/no_stateful_gpu0.log'
log1 = f'{WORK}/no_stateful_gpu1.log'
p0 = launch_gpu(0, GPU0_FAMILIES, log0)
p1 = launch_gpu(1, GPU1_FAMILIES, log1)
print(f'[launch] GPU0 pid={p0.pid} -> {log0}')
print(f'[launch] GPU1 pid={p1.pid} -> {log1}')
print('[launch] tailing logs every ~5 min until both finish...')

# Tail both logs while waiting.  Kaggle truncates very large notebooks so
# we don't dump the whole log here; just print last 40 lines per poll.
def tail(path, n=40):
    try:
        with open(path, 'rb') as fh:
            data = fh.read().decode('utf-8', errors='replace')
        return '\n'.join(data.splitlines()[-n:])
    except FileNotFoundError:
        return '(no log yet)'

while True:
    r0, r1 = p0.poll(), p1.poll()
    elapsed = (time.time() - t0) / 60
    print(f'\n[poll t+{elapsed:.1f}min] GPU0 rc={r0}  GPU1 rc={r1}')
    print('--- GPU0 tail ---'); print(tail(log0))
    print('--- GPU1 tail ---'); print(tail(log1))
    if r0 is not None and r1 is not None:
        break
    time.sleep(300)  # 5 min

print(f'\n[done] elapsed = {(time.time()-t0)/60:.1f} min  GPU0={r0}  GPU1={r1}')
""")

# ---------- Cell 6: list outputs + sanity ----------
cells.append(r"""import json, os, glob
from pathlib import Path

WORK = '/kaggle/working'
OUT = Path(f'{WORK}/lofo_no_stateful')

jsons = sorted(OUT.glob('*.json'))
print(f'\n[result] {len(jsons)} / 14 family JSONs produced\n')

print(f'{"Family":<14} {"MDR":>7} {"AUC":>7} {"TP":>4} {"FN":>4} {"FP":>4}  stateful?')
print('-' * 60)
for fp in jsons:
    d = json.loads(fp.read_text())
    m = d.get('metrics', {})
    stateful = d.get('config', {}).get('stateful_hidden', 'MISSING')
    print(f'{d["family"]:<14} '
          f'{m.get("MDR", float("nan")):>6.2f}% '
          f'{m.get("AUC", float("nan")):>7.4f} '
          f'{m.get("TP", -1):>4} {m.get("FN", -1):>4} {m.get("FP", -1):>4}  '
          f'stateful_hidden={stateful}')

# Verify every JSON has stateful_hidden=False (smoke that the flag stuck)
bad = [fp.name for fp in jsons
       if json.loads(fp.read_text()).get('config', {}).get('stateful_hidden') is not False]
if bad:
    print(f'\n[WARN] these JSONs do NOT have stateful_hidden=False: {bad}')
else:
    print(f'\n[OK] all {len(jsons)} JSONs record stateful_hidden=False')
""")

# ---------- Cell 7: ls + log tails (for debugging in Save Version output) ----------
cells.append(r"""!ls -la /kaggle/working/lofo_no_stateful/ 2>/dev/null
!echo '--- ckpts ---'
!ls /kaggle/working/lofo_no_stateful/ckpt/ 2>/dev/null
!echo '--- GPU0 log (last 80) ---'
!tail -n 80 /kaggle/working/no_stateful_gpu0.log 2>/dev/null
!echo '--- GPU1 log (last 80) ---'
!tail -n 80 /kaggle/working/no_stateful_gpu1.log 2>/dev/null
!du -sh /kaggle/working/tokenize_cache_merged 2>/dev/null
""")


def make_cell(src):
    if isinstance(src, dict):
        return src
    return {"cell_type": "code", "metadata": {},
            "source": src.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


nb = {
    "cells": [make_cell(s) for s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

path = "C:/Users/sukri/Documents/MyProject/ML_Pipeline/training/thesis_main/LOFO_kaggle_no_stateful.ipynb"
with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote:", path)
