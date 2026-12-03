"""Build Colab notebook: SougoLock LOFO with 12-bit offset tokenizer.

Hypothesis (per memory/tokenizer_resolution_limits.md):
  6-bit offset (256 KB cover, 4 KB granularity) wraps for files > 256 KB,
  hiding SougoLock's tail re-read (read N-512..N) behind offset_msb=offset_lsb=0
  identical to a normal read at offset 0. Expanding offset to 12 bits
  (256-byte units, 1 MB cover) should restore the tail-re-read signature.

Test scope:
  - SougoLock fold only (other 13 LOFO folds unchanged)
  - Compare MDR/AUC/MBD3 vs baseline (current 6-bit offset)
  - 18-bit total budget preserved (VOCAB=1024 unchanged):
      offset 6→12 (+6)
      delta_t 4→0 (-4)
      aux 3→1 keep RENAME only (-2)
"""
import json

cells = []

# ---------- Cell 0: clone + GitHub auth ----------
cells.append(r"""import os
PIN = '627056a'

try:
    from google.colab import userdata
    _tok = userdata.get('github')
    with open('/root/.netrc', 'w') as _f:
        _f.write(f'machine github.com\nlogin sukritphiboon\npassword {_tok}\n')
    os.chmod('/root/.netrc', 0o600)
    print('[auth] GITHUB_TOKEN loaded from Colab Secrets')
except Exception as _e:
    print(f'[auth] no GITHUB_TOKEN ({type(_e).__name__}); falling back to public')

REPO = 'https://github.com/sukritphiboon/MyProject.git'
os.chdir('/content')
if not os.path.exists('/content/MyProject'):
    !git clone --depth 30 $REPO
os.chdir('/content/MyProject')
!git fetch --depth 30 origin master
!git checkout $PIN
!git rev-parse HEAD
""")

# ---------- Cell 1: pip ----------
cells.append("!pip install -q kagglehub fastparquet psutil tqdm\n")

# ---------- Cell 2: dataset ----------
cells.append(r"""import os, glob
from google.colab import userdata
os.environ['KAGGLE_USERNAME'] = userdata.get('kaggle_username')
os.environ['KAGGLE_KEY']      = userdata.get('colab')

import kagglehub
DL = kagglehub.dataset_download("brokenin/ransomware-ebpf-io-dataset-v478")
print('dataset DL at:', DL)

hits = glob.glob(f'{DL}/**/SougoLock', recursive=True)
assert hits, f'SougoLock not found under {DL}'
MERGED = os.path.dirname(hits[0])
print('dataset root:', MERGED)
!ls "$MERGED" | head
""")

# ---------- Cell 3: overwrite inference/tokenizer.py with 12-bit version ----------
cells.append(r'''# Disk-level patch — pretokenize and lofo_run_family run as subprocesses,
# so an in-process monkey-patch wouldn\'t reach them. Colab clones the
# repo fresh per session, so this overwrite is non-destructive.
#
# Token layout (10 bits each, VOCAB=1024 unchanged):
#   Token1: type=0(1) | offset_lo(8) | opcode(1)
#   Token2: type=1(1) | offset_hi(4) | size_q(4)  | rename(1)
# Total feature bits: offset(12) + opcode(1) + size(4) + rename(1) = 18
# Dropped vs baseline: delta_t(4), WaR(1), RaR(1). Kept: size, opcode, RENAME.
# Offset coverage: 256-byte units × 4096 buckets = 1,048,576 B = 1 MB

TOKENIZER_12BIT = """# tokenizer.py — 12-bit-offset variant (test build)
import math
# war_rar still imported so any leftover caller does not crash; we just
# do not use overlap bits in this variant.
from war_rar import compute_war_rar_event  # noqa: F401


def remap_opcode(sensor_opcode):
    if sensor_opcode == 2:
        return 0
    return sensor_opcode


def tokenize_event(ts_sec, model_opcode, size, offset,
                   prev_ts_sec, path, last_read_map):
    size_q = min(int(math.log2(float(size) + 1.0)), 15)
    opcode_q = min(model_opcode, 1)
    off_buckets = (int(offset) // 256) & 0xFFF   # 12-bit, 256-byte units
    offset_hi = (off_buckets >> 8) & 0xF
    offset_lo = off_buckets & 0xFF
    rename_flag = 1 if model_opcode == 5 else 0

    token1 = (0 << 9) | (offset_lo << 1) | opcode_q
    token2 = (1 << 9) | (offset_hi << 5) | (size_q << 1) | rename_flag
    return (token1, token2)
"""

import os
target = '/content/MyProject/inference/tokenizer.py'
with open(target, 'w') as f:
    f.write(TOKENIZER_12BIT)
print(f'[patch] wrote 12-bit-offset tokenizer to {target}')

# Sanity check: import the just-written file and exercise it
import importlib, sys
sys.path.insert(0, '/content/MyProject/inference')
import tokenizer
importlib.reload(tokenizer)
import random
rng = random.Random(0)
for _ in range(200):
    o = rng.randint(0, 10_000_000)
    sz = rng.randint(0, 5_000_000)
    op = rng.choice([0, 1, 5])
    t1, t2 = tokenizer.tokenize_event(0.0, op, sz, o, 0.0, "/tmp/x", {})
    assert 0 <= t1 < 1024 and 0 <= t2 < 1024, (t1, t2, o, sz, op)

# Verify tail-re-read distinguishability for files >256 KB (the SougoLock case)
def _off_token(off):
    _, t2 = tokenizer.tokenize_event(0.0, 1, 4096, off, 0.0, "/tmp/x", {})
    return t2

t_zero = _off_token(0)
samples = [
    ("256KB-512", 256 * 1024 - 512),
    ("1MB-512  ", 1024 * 1024 - 512),
    ("2MB-512  ", 2 * 1024 * 1024 - 512),
    ("10MB-512 ", 10 * 1024 * 1024 - 512),
]
print(f"  offset 0           -> token2 = {t_zero}")
for label, off in samples:
    tk = _off_token(off)
    note = "distinct from offset-0" if tk != t_zero else "WRAPS to offset-0 (info lost)"
    print(f"  offset {label}  -> token2 = {tk}    ({note})")
print("[sanity] tokens in [0,1023] for 200 random events OK")
''')

# ---------- Cell 4: pretokenize to dedicated cache_dir ----------
cells.append(r"""import os
WORK = '/content/working'
CACHE_12BIT = f'{WORK}/tokenize_cache_12bit'
os.makedirs(CACHE_12BIT, exist_ok=True)
os.makedirs(f'{WORK}/lofo_sougolock_12bit', exist_ok=True)
os.makedirs(f'{WORK}/lofo_sougolock_12bit/ckpt', exist_ok=True)

# pretokenize.py imports lofo_pipeline._tokenize_file_cached which itself
# calls batch_tokenizer (already monkey-patched in Cell 3).
!python -u ML_Pipeline/training/pretokenize.py \
    --data-root "$MERGED" \
    --cache-dir "$CACHE_12BIT"
""")

# ---------- Cell 5: run SougoLock LOFO ----------
cells.append(r"""import time
WORK = '/content/working'
CACHE_12BIT = f'{WORK}/tokenize_cache_12bit'

# lofo_run_family.py wraps lofo_pipeline.LOFOPipeline.run_one_fold.
# Cache hits are deterministic on the 12-bit tokens we just wrote.
t0 = time.time()
!python -u ML_Pipeline/training/lofo_run_family.py \
    --data-root "$MERGED" \
    --out "$WORK/lofo_sougolock_12bit" \
    --cache-dir "$CACHE_12BIT" \
    --family SougoLock \
    --resume --seed 42

print(f'\n[done] elapsed = {(time.time()-t0)/60:.1f} min')
""")

# ---------- Cell 6: compare baseline vs 12-bit ----------
cells.append(r"""import json, os
from pathlib import Path

WORK = '/content/working'
new_path = Path(f'{WORK}/lofo_sougolock_12bit/SougoLock.json')
baseline_path = Path('/content/MyProject/ML_Pipeline/logs/lofo_merged/SougoLock.json')

assert new_path.exists(), f'No result at {new_path}'
new = json.loads(new_path.read_text())
base = json.loads(baseline_path.read_text()) if baseline_path.exists() else None

def fmt(d, label):
    m = d['metrics']
    print(f'\n=== {label} ===')
    print(f"  MDR        : {m.get('mdr', float('nan')):.4f}")
    print(f"  AUC        : {m.get('auc', float('nan')):.4f}")
    print(f"  TP / FN / FP: {m.get('tp')} / {m.get('fn')} / {m.get('fp')}")
    print(f"  MBD3 (KB)  : {m.get('mbd3_kb', float('nan'))}")
    print(f"  best val   : {d.get('best_val_loss', float('nan')):.4f}")
    if 'probs' in d and 'labels' in d:
        import numpy as np
        probs = np.array(d['probs'])
        labels = np.array(d['labels'])
        mw_probs = probs[labels == 1]
        if len(mw_probs):
            print(f"  malware-prob percentiles: p50={np.median(mw_probs):.6f}  "
                  f"p90={np.quantile(mw_probs, 0.9):.6f}  max={mw_probs.max():.6f}")

fmt(new, '12-bit offset (1 MB coverage)')
if base:
    fmt(base, 'baseline 6-bit offset (256 KB coverage)')

# Save side-by-side artifact for easy thesis comparison.
side_by_side = {
    '12bit': {k: new['metrics'].get(k) for k in
              ['mdr', 'auc', 'tp', 'fn', 'fp', 'mbd3_kb']},
    '6bit_baseline': ({k: base['metrics'].get(k) for k in
                       ['mdr', 'auc', 'tp', 'fn', 'fp', 'mbd3_kb']}
                      if base else None),
    'design': {
        'offset_bits': 12,
        'offset_unit_bytes': 256,
        'offset_coverage_bytes': 256 * 4096,
        'dropped_features': ['delta_t', 'WaR', 'RaR'],
        'kept_features': ['size_q', 'opcode_q', 'RENAME'],
    },
}
out = Path(f'{WORK}/sougolock_12bit_vs_baseline.json')
out.write_text(json.dumps(side_by_side, indent=2))
print(f'\n[save] {out}')
""")

# ---------- Cell 7: bundle + download ----------
cells.append(r"""import shutil, os
shutil.make_archive('/content/sougolock_12bit_result', 'zip',
                    '/content/working/lofo_sougolock_12bit')
print('zip size:', os.path.getsize('/content/sougolock_12bit_result.zip'), 'bytes')
from google.colab import files
files.download('/content/sougolock_12bit_result.zip')
""")


def make_cell(src):
    return {"cell_type": "code", "metadata": {},
            "source": src.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


nb = {
    "cells": [make_cell(s) for s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

path = "C:/Users/sukri/Documents/MyProject/ML_Pipeline/training/thesis_main/SougoLock_12bit_Colab.ipynb"
with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote:", path)
