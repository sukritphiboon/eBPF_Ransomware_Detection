"""Build a ROBUST Kaggle notebook for the LSTM layer ablation (num_layers in {1,2,3})
on the Akira LOFO fold.

Why a rewrite: the first attempt (LOFO_kaggle_layer_ablation.ipynb, run 2026-05) FAILED
to complete even one fold — Akira is the slowest fold (~4001 train procs/epoch) and the
session timed out mid-training; layer3 never started; no result JSON was produced (only
partial ckpts, see ML_Pipeline/logs/lofo_layer_ablation/). The science is fine (Akira is
the discriminating fold, produces real AUC/MDR per layer); the run just never finished.

This build is engineered to SURVIVE Kaggle session limits and partial crashes:
  * PIN = a pushed commit (not 'master')                       -> reproducible infra
  * idempotent by RESULT JSON: a config with a valid Akira.json is skipped
  * epoch-level --resume per config (Akira_latest.pth)         -> continue across sessions
  * crash-tolerant: a config that dies w/o JSON is retried (capped), else deferred
  * 2x T4 parallel: two configs train at once, third follows
  * restores cache + ckpts + JSONs from any attached prior output
  * state derived from JSON presence each run (no stale PIDs across sessions)

Operating model: run it; if the session ends before all 3 JSONs exist, Save Version,
re-attach THIS notebook's output as an Input next session, and re-run. Repeat (usually
2-3 sessions) until Cell 5 shows all three layer configs.
"""
import json

PIN = "87fe00e"   # pushed (origin/master) and has lofo_run_family.py --num-layers

cells = []

# ---------- md: operating instructions ----------
cells.append(("markdown", """# LSTM layer ablation (num_layers = 1 / 2 / 3) — Akira LOFO fold

Defends the `NUM_LAYERS = 1` freeze with **detection metrics** (AUC / MDR), not val-loss.
A prior attempt failed to finish; this notebook is **resume-safe**.

**Inputs to attach (Add Input):**
1. Dataset `brokenin/ransomware-ebpf-io-dataset-v478` (required).
2. *(optional, speeds up)* any prior output containing `tokenize_cache_merged/` (baseline
   token cache) — else it pretokenizes once.
3. *(optional, to continue)* a prior output of THIS notebook (has
   `lofo_layer_ablation/layer*/ckpt/*.pth` + any finished `Akira.json`).

**Each session:** Run All. If Cell 5 does not yet list all 3 layer configs →
**Save Version**, then next session **add this run's output as Input** and Run All again.
Finished configs are skipped automatically; unfinished ones resume from their last epoch.

GPU: **T4 x2**. SEED = 42. Fixed: chunk_size=100, hidden_size=64 (sprint freeze).
"""))

# ---------- Cell 0: clone + auth + checkout PIN ----------
cells.append(("code", """import os
PIN = '%s'   # pushed commit with --num-layers support; bump only to another PUSHED commit

try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("github")
    with open('/root/.netrc', 'w') as _f:
        _f.write(f'machine github.com\\nlogin sukritphiboon\\npassword {_tok}\\n')
    os.chmod('/root/.netrc', 0o600)
    print('[auth] github token loaded')
except Exception as _e:
    print(f'[auth] no token ({type(_e).__name__}); public clone')

REPO = 'https://github.com/sukritphiboon/MyProject.git'
os.chdir('/kaggle/working')
if not os.path.exists('/kaggle/working/MyProject'):
    !git clone --depth 40 $REPO
os.chdir('/kaggle/working/MyProject')
!git fetch --depth 40 origin master
!git checkout $PIN
!git rev-parse HEAD

import sys
sys.path.insert(0, 'ML_Pipeline/training')
from lofo_pipeline import Config
assert hasattr(Config(), 'num_layers'), 'Config.num_layers missing — PIN too old'
print(f'[ok] Config.num_layers default = {Config().num_layers}')
""" % PIN))

# ---------- Cell 1: pip ----------
cells.append(("code", "!pip install -q fastparquet psutil tqdm\n"))

# ---------- Cell 2: locate dataset ----------
cells.append(("code", """import os, glob
hits = glob.glob('/kaggle/input/**/Akira', recursive=True)
# ignore our own restored output dirs that also contain 'Akira'
hits = [h for h in hits if 'lofo_' not in h and '/working/' not in h]
assert hits, 'Attach dataset: brokenin/ransomware-ebpf-io-dataset-v478 as an Input.'
MERGED = os.path.dirname(hits[0])
assert os.path.isdir(os.path.join(MERGED, 'Akira')), f'missing Akira under {MERGED}'
print('dataset root:', MERGED)
!ls "$MERGED" | head
"""))

# ---------- Cell 3: restore (cache + json + ckpt) + pretokenize ----------
cells.append(("code", """import os, glob, shutil
WORK = '/kaggle/working'
CACHE = f'{WORK}/tokenize_cache_merged'      # BASELINE tokenizer cache (shared across layers)
OUT   = f'{WORK}/lofo_layer_ablation'
os.makedirs(CACHE, exist_ok=True)
for L in (1, 2, 3):
    os.makedirs(f'{OUT}/layer{L}/ckpt', exist_ok=True)

rc = rj = rp = 0
# (1) baseline token cache (.pt) — symlink (read-only reuse)
for f in glob.glob('/kaggle/input/**/tokenize_cache_merged/*.pt', recursive=True):
    dst = f'{CACHE}/{os.path.basename(f)}'
    if not os.path.exists(dst):
        try: os.symlink(f, dst)
        except OSError: shutil.copy2(f, dst)
        rc += 1
# (2) finished result JSONs -> skip those configs entirely
for f in glob.glob('/kaggle/input/**/lofo_layer_ablation/layer*/Akira.json', recursive=True):
    Ldir = os.path.basename(os.path.dirname(f))           # layer1/2/3
    dst = f'{OUT}/{Ldir}/Akira.json'
    if not os.path.exists(dst): shutil.copy2(f, dst); rj += 1
# (3) checkpoints (.pth) -> COPY (resume overwrites latest/best in working)
for f in glob.glob('/kaggle/input/**/lofo_layer_ablation/layer*/ckpt/Akira_*.pth', recursive=True):
    Ldir = os.path.basename(os.path.dirname(os.path.dirname(f)))
    dst = f'{OUT}/{Ldir}/ckpt/{os.path.basename(f)}'
    if not os.path.exists(dst): shutil.copy2(f, dst); rp += 1
print(f'[restore] cache={rc}  result-json={rj}  ckpt={rp}')
for L in (1, 2, 3):
    lat = f'{OUT}/layer{L}/ckpt/Akira_latest.pth'
    if os.path.exists(lat):
        import torch
        ep = torch.load(lat, map_location='cpu', weights_only=False).get('epoch', '?')
        print(f'  layer{L}: will resume from epoch {ep}')

# Pretokenize whole data-root once (cheap on resume; needed for the 13 training families).
!python -u ML_Pipeline/training/pretokenize.py --data-root "$MERGED" --cache-dir "$CACHE"
"""))

# ---------- Cell 4: robust 2-GPU driver ----------
cells.append(("code", """# Resume-safe driver: run only INCOMPLETE configs (by valid JSON), 2 on 2x T4,
# epoch-level --resume, crash-tolerant. Safe to re-run after any interruption.
import subprocess, os, time, json

WORK = '/kaggle/working'
CACHE = f'{WORK}/tokenize_cache_merged'
OUT   = f'{WORK}/lofo_layer_ablation'
LAYERS = [1, 2, 3]
NUM_GPUS = 2
FAMILY = 'Akira'
POLL = 30           # seconds between completion checks
HEARTBEAT = 300     # seconds between progress prints (avoid notebook log spam)
MAX_RETRY = 3       # per-config relaunch cap PER SESSION (guards instant-crash loops)

def valid_json(p):
    try:
        d = json.load(open(p)); return 'metrics' in d and d['metrics'].get('AUC') is not None
    except Exception:
        return False
def done(L):
    return valid_json(f'{OUT}/layer{L}/Akira.json')
def hhmm(s):
    return f'{int(s//3600)}h{int((s%3600)//60):02d}m'
def last_real(L):
    p = f'{OUT}/layer{L}.log'
    if not os.path.exists(p): return '(no log yet)'
    try: lines = open(p, errors='ignore').read().splitlines()[-300:]
    except Exception: return '(log unreadable)'
    real = [l for l in lines if l.strip() and 'it/s' not in l and '%|' not in l]
    return real[-1][:140] if real else '(only progress bars so far)'

def launch(L, gpu):
    os.makedirs(f'{OUT}/layer{L}/ckpt', exist_ok=True)
    logf = open(f'{OUT}/layer{L}.log', 'a')
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu),
           'PYTHONUNBUFFERED': '1', 'TRACE_SCAN_WORKERS': '4'}
    cmd = ['python', '-u', 'ML_Pipeline/training/lofo_run_family.py',
           '--family', FAMILY, '--data-root', MERGED,
           '--out', f'{OUT}/layer{L}', '--cache-dir', CACHE,
           '--num-layers', str(L), '--resume', '--seed', '42']
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f'[launch] layer{L} -> GPU{gpu} (pid {p.pid})', flush=True)
    return p

todo = [L for L in LAYERS if not done(L)]
print('done :', [L for L in LAYERS if done(L)], flush=True)
print('todo :', todo, flush=True)
retry = {L: 0 for L in LAYERS}
running = {}        # gpu_id -> (L, Popen)
t0 = time.time(); last_hb = 0.0

while todo or running:
    for gpu in range(NUM_GPUS):                 # fill idle GPUs
        if gpu not in running and todo:
            L = todo.pop(0); running[gpu] = (L, launch(L, gpu))
    time.sleep(POLL)
    for gpu in list(running):                   # reap finished
        L, p = running[gpu]
        if p.poll() is None: continue
        running.pop(gpu)
        if done(L):
            print(f'[OK]   layer{L} finished ({hhmm(time.time()-t0)})', flush=True)
        else:
            retry[L] += 1
            if retry[L] <= MAX_RETRY:
                print(f'[retry] layer{L} exited without a valid JSON '
                      f'(try {retry[L]}/{MAX_RETRY}) — will resume from ckpt', flush=True)
                todo.append(L)
            else:
                print(f'[defer] layer{L} failed {MAX_RETRY}x this session. '
                      f'See layer{L}.log; resume next session.', flush=True)
    now = time.time()
    if now - last_hb >= HEARTBEAT and running:
        last_hb = now
        for gpu, (L, _) in running.items():
            print(f'   [{hhmm(now-t0)}] GPU{gpu} layer{L}: {last_real(L)}', flush=True)
        print(f'   remaining todo: {todo}', flush=True)

print('\\n=== session end ===', flush=True)
print('done   :', [L for L in LAYERS if done(L)], flush=True)
miss = [L for L in LAYERS if not done(L)]
print('missing:', miss, flush=True)
if miss:
    print('-> Save Version, re-attach THIS output next session, Run All to continue.', flush=True)
else:
    print('-> ALL THREE CONFIGS DONE. Run Cell 5 for the comparison.', flush=True)
"""))

# ---------- Cell 5: aggregate + verdict ----------
cells.append(("code", """import json, os
from pathlib import Path
WORK = '/kaggle/working'
OUT = Path(f'{WORK}/lofo_layer_ablation')
base_p = Path('/kaggle/working/MyProject/ML_Pipeline/logs/lofo_merged/Akira.json')
baseline = json.loads(base_p.read_text()) if base_p.exists() else None

def n_params(L):
    cp = OUT / f'layer{L}' / 'ckpt' / 'Akira_best.pth'
    if not cp.exists(): return '?'
    import torch
    sd = torch.load(cp, map_location='cpu', weights_only=False)
    ms = sd.get('model_state', sd)
    return f'{sum(v.numel() for v in ms.values() if hasattr(v, "numel")):,}'

print(f'{"layers":>6} {"params":>11} {"AUC":>8} {"MDR%":>7} {"TP/FN/FP":>11} {"MBD3KB":>9} {"best_val":>9}')
print('-' * 70)
if baseline:
    m = baseline['metrics']
    print(f'{"base":>6} {"?":>11} {m["AUC"]:>8.4f} {m["MDR"]:>7.2f} '
          f'{m["TP"]}/{m["FN"]}/{m["FP"]:<5} {m.get("MBD3_KB",0):>9.1f} '
          f'{baseline.get("best_val_loss",0):>9.4f}   (lofo_merged ref, 1-layer)')

rows = {}
for L in (1, 2, 3):
    p = OUT / f'layer{L}' / 'Akira.json'
    if not p.exists():
        print(f'{L:>6}  (no result yet — run more sessions)'); continue
    d = json.loads(p.read_text()); m = d['metrics']; rows[L] = m
    print(f'{L:>6} {n_params(L):>11} {m["AUC"]:>8.4f} {m["MDR"]:>7.2f} '
          f'{m["TP"]}/{m["FN"]}/{m["FP"]:<5} {m.get("MBD3_KB",0):>9.1f} '
          f'{d.get("best_val_loss",0):>9.4f}')

if 1 in rows and (2 in rows or 3 in rows):
    base_auc, base_mdr = rows[1]['AUC'], rows[1]['MDR']
    better = [L for L in (2, 3) if L in rows and
              (rows[L]['AUC'] > base_auc + 0.001 or rows[L]['MDR'] < base_mdr - 0.5)]
    print('\\nVERDICT:')
    if not better:
        print('  Deeper LSTMs (2/3 layers) do NOT improve detection (AUC/MDR) over 1 layer')
        print('  -> empirically justifies NUM_LAYERS = 1 (compact + no accuracy cost).')
    else:
        print(f'  layers {better} improved detection over 1 layer — revisit the freeze.')
else:
    print('\\n(need layer1 + at least one of layer2/3 to render a verdict)')

(Path(WORK) / 'layer_ablation_summary.json').write_text(json.dumps(
    {'baseline': baseline['metrics'] if baseline else None,
     'layers': {f'layer{L}': rows[L] for L in rows}}, indent=2))
print(f'\\n[save] {WORK}/layer_ablation_summary.json')
"""))

# ---------- Cell 6: list outputs ----------
cells.append(("code", """!ls -la /kaggle/working/lofo_layer_ablation/layer1 /kaggle/working/lofo_layer_ablation/layer2 /kaggle/working/lofo_layer_ablation/layer3 2>&1 | head -40
!echo '--- summary ---'; cat /kaggle/working/layer_ablation_summary.json 2>/dev/null
"""))


def make(kind, src):
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}

nb = {
    "cells": [make(k, s) for k, s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = "ML_Pipeline/training/thesis_main/LOFO_kaggle_layer_ablation.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, "| cells:", len(nb["cells"]))
