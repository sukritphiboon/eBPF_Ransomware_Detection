"""Emit LOFO_noaux_size_ablate_Kaggle.ipynb — gold-standard causal test of whether
the SIZE field carries Guunra's detection signal under no-aux.

Probe (probe_guunra_noaux_fingerprint.py) showed, in linear token space, that Guunra's
no-aux detectability is dominated by opcode-saturation + volume, with size only secondary
(AUC 0.92) and offset weak (0.73). This notebook tests that causally on the uLSTM itself:
retrain the Guunra LOFO fold with no-aux AND the size field flattened. If MDR stays 0%,
size is NOT load-bearing (opcode-saturation/volume carry detection); if MDR collapses, size
was load-bearing after all.

ABLATE flag also supports 'opcode' / 'offset' arms (all on top of no-aux) for completeness.
"""
import json, os

PIN = "87fe00e"  # pushed P1 commit; has lofo_run_family.py / pretokenize.py / lofo_pipeline.py

c0 = """# Gold-standard size-ablation (no-aux) — Guunra LOFO fold, 1× T4

Causal follow-up to `probe_guunra_noaux_fingerprint.py`.

| Variant | offset | delta_t | size | opcode | aux (WaR/RaR/RENAME) |
|---|---|---|---|---|---|
| Baseline | 6-bit | yes | log2 | R/W | yes |
| no-aux | 6-bit | yes | log2 | R/W | **0** |
| **no-aux + flatten size (THIS, ABLATE='size')** | 6-bit | yes | **0** | R/W | 0 |

**Question.** Under no-aux, Guunra still detects at MDR 0% / AUC 1.0 even though RENAME is gone
(opcode_q clips 5→1). The local probe attributes this to opcode-saturation (100% non-READ) +
volume, NOT size. This notebook proves it on the actual μLSTM.

**Decision rule (Cell 6).**
- Guunra MDR stays **0%** → size is NOT load-bearing; opcode-saturation + volume carry detection (probe confirmed).
- Guunra MDR **rises** → size WAS load-bearing; revise the probe conclusion.

`ABLATE` (Cell 4) = `'size'` (default) | `'opcode'` | `'offset'` — each flattens that field on top of no-aux.
Single Guunra fold on 1× T4 (~1–2 h after pretokenize). SEED=42.
"""

c1 = f"""import os
PIN = '{PIN}'   # pushed commit with training infra; update if you push a newer one

try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("github")
    with open('/root/.netrc', 'w') as _f:
        _f.write(f'machine github.com\\nlogin sukritphiboon\\npassword {{_tok}}\\n')
    os.chmod('/root/.netrc', 0o600)
    print('[auth] github token loaded')
except Exception as _e:
    print(f'[auth] no token ({{type(_e).__name__}}); public clone')

REPO = 'https://github.com/sukritphiboon/MyProject.git'
os.chdir('/kaggle/working')
if not os.path.exists('/kaggle/working/MyProject'):
    !git clone --depth 30 $REPO
os.chdir('/kaggle/working/MyProject')
!git fetch --depth 30 origin master
!git checkout $PIN
!git rev-parse HEAD
"""

c2 = "!pip install -q fastparquet psutil tqdm"

c3 = """import os, glob

def _locate(needle, family='Guunra'):
    hits = glob.glob(f'/kaggle/input/**/{needle}/**/{family}', recursive=True)
    return os.path.dirname(hits[0]) if hits else None

MERGED = _locate('ransomware-ebpf-io-dataset-v478')
assert MERGED, 'Attach dataset: brokenin/ransomware-ebpf-io-dataset-v478 as an Input.'
assert os.path.isdir(os.path.join(MERGED, 'Guunra')), f'missing Guunra under: {MERGED}'
print('dataset root:', MERGED)
!ls "$MERGED" | head
"""

c4 = '''# Cell 4 - Patch tokenizer to (no-aux + flatten ABLATE), restore prior outputs, pretokenize.
#
# All arms keep aux=0 (no-aux). ABLATE additionally flattens ONE base field:
#   'size'   -> size_q   = 0   (gold standard requested)
#   'opcode' -> opcode_q = 0   (tests the dominant opcode-saturation hypothesis)
#   'offset' -> offset   = 0
# Cache + output namespaces include ABLATE so arms never collide.
import shutil, glob as g, os as o

ABLATE = 'size'          # <-- 'size' | 'opcode' | 'offset'
assert ABLATE in ('size', 'opcode', 'offset')

_size_line   = "    size_q = 0" if ABLATE == 'size' else "    size_q = min(int(math.log2(float(size) + 1.0)), 15)"
_opcode_line = "    opcode_q = 0" if ABLATE == 'opcode' else "    opcode_q = min(model_opcode, 1)"
_offset_line = "    offset_pages = 0" if ABLATE == 'offset' else "    offset_pages = int(offset / 4096)"

TOKENIZER = f\'\'\'# tokenizer.py - no-aux + flatten {ABLATE} (gold-standard ablation build)
import math
from war_rar import compute_war_rar_event  # noqa: F401 - API compat


def remap_opcode(sensor_opcode):
    if sensor_opcode == 2:
        return 0
    return sensor_opcode


def tokenize_event(ts_sec, model_opcode, size, offset,
                   prev_ts_sec, path, last_read_map):
    lapse = ts_sec - prev_ts_sec
    if lapse < 0:
        lapse = 0.0
    delta_t = min(int(math.log2(lapse * 1000.0 + 1.0)), 15)
{_size_line}
{_opcode_line}
{_offset_line}
    offset_msb = (offset_pages >> 2) & 0xF
    offset_lsb = offset_pages & 0x3

    auxiliary = 0  # no-aux

    token1 = (0 << 9) | (delta_t << 5) | (size_q << 1) | opcode_q
    token2 = (1 << 9) | (offset_msb << 5) | (offset_lsb << 3) | auxiliary
    return (token1, token2)
\'\'\'

target = '/kaggle/working/MyProject/inference/tokenizer.py'
with open(target, 'w') as f:
    f.write(TOKENIZER)
print(f'[patch] wrote no-aux + flatten {ABLATE} tokenizer')

# Sanity: aux always 0, and the ablated field is constant across inputs
import importlib, sys
sys.path.insert(0, '/kaggle/working/MyProject/inference')
import tokenizer; importlib.reload(tokenizer)
t1a, t2a = tokenizer.tokenize_event(0.0, 1, 100, 0,     0.0, '/x', {})
t1b, t2b = tokenizer.tokenize_event(0.0, 1, 999999, 0,  0.0, '/x', {})  # different size
assert (t2a & 0x7) == 0 and (t2b & 0x7) == 0, 'aux not zeroed'
if ABLATE == 'size':
    sa, sb = (t1a >> 1) & 0xF, (t1b >> 1) & 0xF
    assert sa == 0 and sb == 0, f'size_q not flattened: {sa},{sb}'
    print('[sanity] aux=0 AND size_q=0 regardless of size  -> ablation active')
else:
    print('[sanity] aux=0  -> no-aux active')

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_noaux_{ABLATE}'
CACHE = f'{WORK}/tokenize_cache_noaux_{ABLATE}'   # SEPARATE per arm
o.makedirs(OUT, exist_ok=True); o.makedirs(CACHE, exist_ok=True)

# Restore prior session outputs / cache / CHECKPOINTS so this run CONTINUES
# instead of recomputing.  Resume target = a previous notebook's output added as
# an Input.  Arm-specific names (lofo_noaux_{ABLATE} / tokenize_cache_noaux_{ABLATE})
# guard against reusing a DIFFERENT tokenizer's cache or ckpt (would corrupt the ablation).
# Set to a prior SIZE-ABLATION run's output (must contain lofo_noaux_{ABLATE}/ and
# tokenize_cache_noaux_{ABLATE}/).  Leave '' for a fresh run.  WARNING: a plain
# no-aux output (tokenize_cache_no_aux/) is a DIFFERENT tokenizer (size kept) —
# its cache/ckpt are NOT reusable here and are correctly ignored by the arm globs.
RESUME_FROM = ''   # e.g. '/kaggle/input/notebooks/<user>/<prior-size-ablation-slug>'
CKPT = f'{OUT}/Guunra/ckpt'
o.makedirs(CKPT, exist_ok=True)
print('[resume] target:', RESUME_FROM,
      '(mounted)' if o.path.isdir(RESUME_FROM) else '(NOT mounted -> recursive /kaggle/input fallback)')

rj = rc = rp = 0
# (1) result JSON(s) for this arm -- if the old run FINISHED, --resume will skip retrain
src = g.glob(f'/kaggle/input/**/lofo_noaux_{ABLATE}', recursive=True)
for f in g.glob(f'/kaggle/input/**/lofo_noaux_{ABLATE}/**/*.json', recursive=True):
    dst = o.path.join(OUT, o.path.relpath(f, src[0])) if src else o.path.join(OUT, o.path.basename(f))
    o.makedirs(o.path.dirname(dst), exist_ok=True)
    if not o.path.exists(dst): shutil.copy2(f, dst); rj += 1
# (2) token cache (.pt) for THIS arm only -- symlink (read-only reuse, never overwritten)
for f in g.glob(f'/kaggle/input/**/tokenize_cache_noaux_{ABLATE}/*.pt', recursive=True):
    dst = o.path.join(CACHE, o.path.basename(f))
    if not o.path.exists(dst):
        try: o.symlink(f, dst)
        except OSError: shutil.copy2(f, dst)
        rc += 1
# (3) checkpoints (.pth) for THIS arm -> COPY (resume overwrites latest/best in working)
for f in g.glob(f'/kaggle/input/**/lofo_noaux_{ABLATE}/Guunra/ckpt/*.pth', recursive=True):
    dst = o.path.join(CKPT, o.path.basename(f))
    if not o.path.exists(dst): shutil.copy2(f, dst); rp += 1
print(f'[restore] {rj} JSONs, {rc} cache files, {rp} checkpoints (.pth)')

# Confirm what resume will actually do, and help reconcile names if nothing matched.
lat = o.path.join(CKPT, 'Guunra_latest.pth')
if o.path.exists(lat):
    import torch as _t
    _ep = _t.load(lat, map_location='cpu', weights_only=False).get('epoch', '?')
    print(f'[resume] Guunra_latest.pth restored -> training CONTINUES from epoch {_ep}')
else:
    print('[resume] no Guunra_latest.pth -> would train from scratch.')
    if o.path.isdir(RESUME_FROM):
        sample = (g.glob(f'{RESUME_FROM}/**/*.pth', recursive=True)[:10]
                  + g.glob(f'{RESUME_FROM}/**/*.pt', recursive=True)[:5])
        print('[resume] files under target (reconcile dir names if these differ from the arm globs):')
        for x in sample:
            print('   ', x)
        if not sample:
            print('    (no .pth/.pt found under target)')

# Pretokenize whole data-root (LOFO trains on the other 13 families + benign). Cheap on resume.
!python -u ML_Pipeline/training/pretokenize.py --data-root "$MERGED" --cache-dir "$CACHE"
'''

c5 = """# Cell 5 - Train the single Guunra LOFO fold on 1x T4 (LIVE status, de-spammed).
#
# Shows real-time progress WITHOUT flooding: event lines (scan / epoch summaries /
# results) print immediately; tqdm progress bars are throttled to one heartbeat every
# THROTTLE_S seconds. The full, unfiltered log is still written to disk.
import subprocess, os, time, datetime, re

WORK = '/kaggle/working'
OUT = f'{WORK}/lofo_noaux_{ABLATE}'
CACHE = f'{WORK}/tokenize_cache_noaux_{ABLATE}'
fam_out = f'{OUT}/Guunra'
os.makedirs(f'{fam_out}/ckpt', exist_ok=True)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '0'
env['PYTHONUNBUFFERED'] = '1'        # child flushes immediately
env['TRACE_SCAN_WORKERS'] = '4'

cmd = (
    "python -u ML_Pipeline/training/lofo_run_family.py "
    f"--family Guunra --data-root \\"{MERGED}\\" --out \\"{fam_out}\\" "
    f"--cache-dir \\"{CACHE}\\" --resume --seed 42"
)
log = f'{WORK}/noaux_{ABLATE}_guunra.log'
print('[train]', cmd, flush=True)

def hhmmss(sec):
    return str(datetime.timedelta(seconds=int(sec)))

PROGRESS = re.compile(r'it/s|%\\|')   # tqdm bar signatures
THROTTLE_S = 20.0                     # at most one progress heartbeat per 20 s

t0 = time.time()
last_progress = 0.0
with open(log, 'w', encoding='utf-8') as lf:
    p = subprocess.Popen(cmd, shell=True, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding='utf-8', errors='replace', bufsize=1)
    for line in p.stdout:                         # text mode turns tqdm \\r into lines
        lf.write(line); lf.flush()                # log keeps EVERYTHING
        s = line.rstrip()
        if not s:
            continue
        now = time.time()
        if PROGRESS.search(s):                    # tqdm bar -> heartbeat only
            if now - last_progress >= THROTTLE_S:
                print(f'[{hhmmss(now - t0)}] {s}', flush=True)
                last_progress = now
        else:                                     # real event line -> always show
            print(f'[{hhmmss(now - t0)}] {s}', flush=True)
    p.wait()
print(f'[train] exit {p.returncode} after {hhmmss(time.time() - t0)}  -> log {log}', flush=True)
"""

c6 = """# Cell 6 - Verdict: does flattening the ablated field break Guunra under no-aux?
import json, os
WORK = '/kaggle/working'
fp = f'{WORK}/lofo_noaux_{ABLATE}/Guunra/Guunra.json'
assert os.path.exists(fp), f'no result yet: {fp}'
m = json.load(open(fp))['metrics']

# references (this repo): ML_Pipeline/logs/no_aux/Guunra.json + baseline LOFO
NOAUX   = {'MDR': 0.0, 'AUC': 1.0, 'TP': 29, 'FN': 0, 'FP': 9}   # no-aux (aux dropped, size kept)
BASE    = {'MDR': 0.0, 'AUC': 1.0, 'TP': 29, 'FN': 0, 'FP': 8}   # full baseline

print(f'=== Guunra: no-aux + flatten {ABLATE} ===')
print(f"  MDR={m['MDR']:.2f}%  AUC={m['AUC']:.4f}  TP={m['TP']} FN={m['FN']} FP={m['FP']}  MBD3={m.get('MBD3_KB')}KB")
print(f"  ref no-aux : MDR={NOAUX['MDR']:.2f}%  AUC={NOAUX['AUC']:.4f}  TP={NOAUX['TP']} FN={NOAUX['FN']}")
print(f"  ref base   : MDR={BASE['MDR']:.2f}%  AUC={BASE['AUC']:.4f}")

if ABLATE == 'size':
    if m['MDR'] <= 1.0:
        print('\\nVERDICT: MDR still ~0% -> SIZE is NOT load-bearing for Guunra under no-aux.')
        print('         Detection survives on opcode-saturation + volume (probe CONFIRMED).')
    else:
        print(f"\\nVERDICT: MDR rose to {m['MDR']:.1f}% -> SIZE WAS load-bearing. Revise probe conclusion.")
else:
    print(f"\\nVERDICT ({ABLATE} arm): compare MDR/AUC above against the no-aux reference.")
"""

c7 = """# Cell 7 - log tail for next-session diagnostics
!echo '=== Guunra train log tail ==='; tail -120 /kaggle/working/noaux_*_guunra.log 2>/dev/null"""

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}
def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

nb = {
    "cells": [md(c0), code(c1), code(c2), code(c3), code(c4), code(c5), code(c6), code(c7)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = "ML_Pipeline/training/thesis_main/LOFO_noaux_size_ablate_Kaggle.ipynb"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, "cells:", len(nb["cells"]))
