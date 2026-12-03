"""Build Kaggle notebook for Setup A (Akira log-path-only cap=100 retrain).

Generates `ML_Pipeline/training/thesis_main/LOFO_Akira_SetupA_Kaggle.ipynb`.

Setup A purpose: isolate the log-spam factor (vs volume / sequence-length /
class-balance) by capping events ONLY on the dominant path per PID when its
share > 0.80. See Ch4 §4.7.1 PARA_3 (post-2026-05-21 expansion) and the
no-stateful 14/14 result for cross-axis independent evidence of sequence-
level dilution.

Single-fold (Akira only) since LOFO leaves Akira out for the very test
we care about.  ~10-16 hour runtime on Kaggle T4 (single GPU is fine for
1 fold; 2x T4 wouldn't speed up a sequential recurrence anyway).
"""
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

PIN = "691facf"  # feat(ablation): Setup A — behavioural log-path-only event cap (also Tab 4.C handoff)

nb = new_notebook()

nb.cells.append(new_markdown_cell("""# LOFO ablation: Setup A — log-path-only cap (Akira, 1 fold)

Tests Ch4 §4.7.1 causal hypothesis: *log-spam concentration on the dominant path — not volume per se — is the active mechanism behind Akira FN procs.*

Setup A caps events ONLY on the dominant path per PID, when that path's event share exceeds `0.80` (matching the Setup D "log-only writer" definition). Other paths in the same PID stay uncapped, so encryption-signature events are preserved.

Independent corroboration from `memory/no_stateful_ablation_complete_2026_05_23.md`: removing cross-chunk hidden carry-over (no-stateful) recovers Akira to MDR=0%, confirming dilution at the statefulness axis. Setup A tests the path-distribution axis.

**Configuration:**
- Accelerator: **GPU T4 x1** (single fold; no benefit from 2×T4 — LSTM recurrence + per-process gradient accumulation are sequential per `memory/kaggle_multi_gpu_parallel.md`)
- Input dataset: `brokenin/ransomware-ebpf-io-dataset-v478` (merged tree, 14 families)
- Add-ons → Secrets → `github` (PAT for private repo clone)
- **Save Version → Add Notebook Output as Data** so the output JSON survives session restart

**Expected verdict heuristic (from §4.7.1 PARA_3 framing):**
- If MDR drops from 16.79% toward 5.84% (broad cap result) → log-spam IS the active causal factor (Setup A succeeds)
- If MDR stays close to 16.79% → volume / sequence-length is the active factor, not log-spam (Setup A null result)
- Either outcome is a publishable causal conclusion — both clarify §4.7.1 PARA_3 caveat.
"""))

nb.cells.append(new_code_cell(f"""import os
PIN = '{PIN}'  # feat(ablation): Setup A log-path-only cap (in lofo_pipeline.py + lofo_run_family.py)

try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("github")
    with open('/root/.netrc', 'w') as _f:
        _f.write(f'machine github.com\\nlogin sukritphiboon\\npassword {{_tok}}\\n')
    os.chmod('/root/.netrc', 0o600)
    print('[auth] github token loaded from Kaggle Secrets')
except Exception as _e:
    print(f'[auth] no github token ({{type(_e).__name__}}); falling back to public')

REPO = 'https://github.com/sukritphiboon/MyProject.git'
os.chdir('/kaggle/working')
if not os.path.isdir('MyProject'):
    !git clone --quiet $REPO
os.chdir('/kaggle/working/MyProject')
!git fetch --quiet origin
!git checkout --quiet {{PIN}}
!git log -1 --format='%h %s'

# Assert Setup A code is present (smoke check)
import subprocess
r = subprocess.run(['grep', '-c', 'log_path_only_cap',
                    'ML_Pipeline/training/lofo_pipeline.py'],
                   capture_output=True, text=True)
assert int(r.stdout.strip()) >= 5, (
    f'Setup A code missing in lofo_pipeline.py: grep count = {{r.stdout.strip()}}')
r = subprocess.run(['grep', '-c', 'log-path-only-cap',
                    'ML_Pipeline/training/lofo_run_family.py'],
                   capture_output=True, text=True)
assert int(r.stdout.strip()) >= 1, (
    f'Setup A CLI flag missing in lofo_run_family.py: grep count = {{r.stdout.strip()}}')
print('[smoke] Setup A code present in pinned commit')
"""))

nb.cells.append(new_code_cell("!pip install -q fastparquet psutil tqdm"))

nb.cells.append(new_code_cell("""import os, glob

def _locate(needle, family='Akira'):
    hits = glob.glob(f'/kaggle/input/**/{needle}/**/{family}', recursive=True)
    return os.path.dirname(hits[0]) if hits else None

MERGED = _locate('ransomware-ebpf-io-dataset-v478')
assert MERGED, 'Attach dataset: brokenin/ransomware-ebpf-io-dataset-v478 as an Input.'
assert os.path.isdir(os.path.join(MERGED, 'Akira')), f'missing Akira under: {MERGED}'
print('dataset root:', MERGED)
!ls "$MERGED" | head
"""))

nb.cells.append(new_code_cell("""import shutil, glob as g, os as o

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_setup_a'
# Separate cache from baseline & cap=100 — Setup A uses __logcap100__share80 suffix
# in the cache key, so it cannot collide, but a separate dir keeps things tidy.
CACHE = f'{WORK}/tokenize_cache_setup_a'

o.makedirs(OUT, exist_ok=True)
o.makedirs(f'{OUT}/ckpt', exist_ok=True)
o.makedirs(CACHE, exist_ok=True)

restored_json = restored_ckpt = restored_cache = 0

# Restore prior Setup A JSON / ckpts from earlier sessions (resume-friendly)
for f in g.glob('/kaggle/input/**/lofo_setup_a/*.json', recursive=True):
    dst = o.path.join(OUT, o.path.basename(f))
    if not o.path.exists(dst):
        shutil.copy2(f, dst); restored_json += 1
for f in g.glob('/kaggle/input/**/lofo_setup_a/ckpt/*.pth', recursive=True):
    dst = o.path.join(OUT, 'ckpt', o.path.basename(f))
    if not o.path.exists(dst):
        shutil.copy2(f, dst); restored_ckpt += 1
for f in g.glob('/kaggle/input/**/tokenize_cache_setup_a/*.pt', recursive=True):
    dst = o.path.join(CACHE, o.path.basename(f))
    if not o.path.exists(dst):
        shutil.copy2(f, dst); restored_cache += 1
print(f'[restore] {restored_json} JSON / {restored_ckpt} ckpt / {restored_cache} cache file(s)')
"""))

nb.cells.append(new_code_cell("""# Single-fold run (Akira only) — Setup A configuration:
#   --log-path-only-cap 100             (cap dominant path to 100 events)
#   --log-path-share-threshold 0.80     (Setup D 'log-only writer' definition)
#   --resume                            (skip if result JSON already present)
#
# Per-fold ckpt under ckpt/Akira_*.pth resumes mid-training across session restarts.

import subprocess, time, os

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_setup_a'
CACHE = f'{WORK}/tokenize_cache_setup_a'

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '0'
env['PYTHONUNBUFFERED'] = '1'

cmd = [
    'python', '-u', 'ML_Pipeline/training/lofo_run_family.py',
    '--family', 'Akira',
    '--data-root', MERGED,
    '--out', OUT,
    '--cache-dir', CACHE,
    '--log-path-only-cap', '100',
    '--log-path-share-threshold', '0.80',
    '--resume',
    '--seed', '42',
]
print('[launch]', ' '.join(cmd))
t0 = time.time()
log_path = f'{WORK}/setup_a.log'
with open(log_path, 'wb') as logf:
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)

def tail(path, n=40):
    try:
        with open(path, 'rb') as fh:
            data = fh.read().decode('utf-8', errors='replace')
        return '\\n'.join(data.splitlines()[-n:])
    except FileNotFoundError:
        return '(no log yet)'

while True:
    rc = p.poll()
    elapsed = (time.time() - t0) / 60
    print(f'\\n[poll t+{elapsed:.1f}min] rc={rc}')
    print('--- log tail ---')
    print(tail(log_path))
    if rc is not None:
        break
    time.sleep(300)  # 5 min

print(f'\\n[done] elapsed = {(time.time()-t0)/60:.1f} min  rc={rc}')
"""))

nb.cells.append(new_code_cell("""import json
from pathlib import Path

WORK = '/kaggle/working'
OUT = Path(f'{WORK}/lofo_setup_a')
result = OUT / 'Akira.json'
assert result.exists(), f'no result JSON at {result}'

d = json.loads(result.read_text())
m = d.get('metrics', {})
c = d.get('config', {})

print('=== Setup A — Akira fold ===\\n')
print(f'  log_path_only_cap          = {c.get("log_path_only_cap")}')
print(f'  log_path_share_threshold   = {c.get("log_path_share_threshold")}')
print(f'  per_path_event_cap         = {c.get("per_path_event_cap")} (should be 0)')
print(f'  stateful_hidden            = {c.get("stateful_hidden")} (should be True)')

print('\\n=== Result ===')
print(f'  MDR          = {m.get("MDR"):.2f}%')
print(f'  AUC          = {m.get("AUC"):.4f}')
print(f'  TP / FN      = {m.get("TP")} / {m.get("FN")}')
print(f'  FP / TN      = {m.get("FP")} / {m.get("TN")}')
print(f'  Precision    = {m.get("Precision"):.4f}')
print(f'  Recall       = {m.get("Recall"):.4f}')
print(f'  F1           = {m.get("F1"):.4f}')
print(f'  MBD3 (KB)    = {m.get("MBD3_KB")}')

baseline_mdr = 16.79
broad_cap_mdr = 5.84
mdr = m.get('MDR', float('nan'))

print('\\n=== Verdict (Ch4 §4.7.1 PARA_3 framing) ===')
print(f'  Baseline (no cap)      : MDR = {baseline_mdr:.2f}%')
print(f'  Broad per-path-cap=100 : MDR = {broad_cap_mdr:.2f}%')
print(f'  Setup A (log-only)     : MDR = {mdr:.2f}%')
if mdr <= broad_cap_mdr + 2.0:
    print('  -> Setup A matches the broad-cap result. Log-spam IS the active causal factor.')
    print('     §4.7.1 PARA_3 can be upgraded from "correlational" to "causally established".')
elif mdr <= baseline_mdr * 0.7:
    print('  -> Setup A partially recovers detection. Log-spam is one factor among several.')
    print('     §4.7.1 PARA_3 should reflect partial causal attribution.')
else:
    print('  -> Setup A null result. Volume / sequence-length is the dominant factor.')
    print('     §4.7.1 PARA_3 framing should pivot: log-spam alone does not cause the FN.')
"""))

nb.cells.append(new_code_cell("""!ls -la /kaggle/working/lofo_setup_a/ 2>/dev/null
!echo '--- ckpts ---'
!ls /kaggle/working/lofo_setup_a/ckpt/ 2>/dev/null
!echo '--- log tail (last 80 lines) ---'
!tail -n 80 /kaggle/working/setup_a.log 2>/dev/null
!du -sh /kaggle/working/tokenize_cache_setup_a 2>/dev/null
"""))

OUT = "ML_Pipeline/training/thesis_main/LOFO_Akira_SetupA_Kaggle.ipynb"
nbformat.write(nb, OUT)
print(f"wrote {OUT} with {len(nb.cells)} cells, pinned to {PIN}")
