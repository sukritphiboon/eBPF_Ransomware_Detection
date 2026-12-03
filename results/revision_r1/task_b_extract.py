"""Driver: build the exact benign/malware file plan of baseline_learned.main(), then extract features
per file with a per-file cache so the job can be stopped and resumed (each call has a time limit).
Usage: python task_b_extract.py plan | run <budget_seconds> | status
"""
import os, sys, glob, time, pickle, hashlib, multiprocessing as mp
import numpy as np
from sklearn.model_selection import train_test_split
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task_b_features as tf
bl = tf.bl; ROOT = tf.ROOT
DATA = os.path.join(ROOT, 'dataset_final_for_ai')
CACHE = os.path.join(HERE, 'cache_features'); os.makedirs(CACHE, exist_ok=True)
PLAN = os.path.join(CACHE, 'plan.pkl')

def key(kind, f):
    return os.path.join(CACHE, f"{kind}_{hashlib.sha1(os.path.relpath(f, ROOT).encode()).hexdigest()[:16]}.pkl")

def make_plan():
    t0 = time.time()
    benign_files = sorted(f for f in glob.glob(os.path.join(DATA, 'Benign_Only', '**', '*.parquet'), recursive=True)
                          if not any(s in f for s in bl.SKIP_PATH_SUBSTRINGS)
                          and '_filtered' not in os.path.splitext(os.path.basename(f))[0])
    b_trainval, b_test = train_test_split(benign_files, test_size=0.2, random_state=bl.SEED)
    b_train, b_val = train_test_split(b_trainval, test_size=0.125, random_state=bl.SEED)
    print(f"benign files {len(benign_files)} -> train {len(b_train)} / val {len(b_val)} / test {len(b_test)}")
    btr_idx = bl.scan_benign_index(b_train); bte_idx = bl.scan_benign_index(b_test)
    rng = np.random.default_rng(bl.SEED)
    def subsample(idx, cap):
        if len(idx) <= cap: return idx
        return [idx[i] for i in sorted(rng.choice(len(idx), cap, replace=False))]
    btr_sel, bte_sel = subsample(btr_idx, bl.BENIGN_TRAIN_CAP), subsample(bte_idx, bl.BENIGN_TEST_CAP)
    print(f"benign pool train {len(btr_idx)} -> {len(btr_sel)} | test {len(bte_idx)} -> {len(bte_sel)}  (existing json: 255691 / 72191)")
    mw_files = {}
    for fam in bl.FAMILIES:
        mw_files[fam] = sorted(f for f in glob.glob(os.path.join(DATA, fam, '**', 'recording_filtered.parquet'), recursive=True)
                               if not any(s in f for s in bl.SKIP_PATH_SUBSTRINGS))
    plan = dict(btr_sel=btr_sel, bte_sel=bte_sel, mw_files=mw_files, pool=(len(btr_idx), len(bte_idx)))
    pickle.dump(plan, open(PLAN, 'wb'))
    print('plan saved in', round(time.time() - t0, 1), 's; malware files:', sum(len(v) for v in mw_files.values()))

def tasks():
    plan = pickle.load(open(PLAN, 'rb'))
    out = []
    for kind, sel in (('btr', plan['btr_sel']), ('bte', plan['bte_sel'])):
        by = {}
        for f, pid in sel: by.setdefault(f, set()).add(int(pid))
        out += [(kind, f, pids) for f, pids in by.items()]
    for fam, files in plan['mw_files'].items():
        out += [('mw', f, None) for f in files]
    return out

def work(t):
    kind, f, pids = t
    feats = tf.extract_file(f, pids=pids, malware=(kind == 'mw'))
    tmp = key(kind, f) + '.tmp'
    pickle.dump(feats, open(tmp, 'wb')); os.replace(tmp, key(kind, f))
    return os.path.basename(os.path.dirname(f)) if kind == 'mw' else os.path.basename(f), len(feats)

def run(budget):
    t0 = time.time()
    todo = [t for t in tasks() if not os.path.exists(key(t[0], t[1]))]
    todo.sort(key=lambda t: -os.path.getsize(t[1]))
    total = len(tasks()); print(f"{total - len(todo)}/{total} files cached; {len(todo)} to do")
    ctx = mp.get_context('fork'); pool = ctx.Pool(2); pend = []; done = 0
    try:
        while (todo or pend):
            for p in list(pend):
                if p.ready():
                    p.get(); pend.remove(p); done += 1
            while todo and len(pend) < 2 and time.time() - t0 < budget:
                pend.append(pool.apply_async(work, (todo.pop(0),)))
            if not pend and (not todo or time.time() - t0 >= budget): break
            time.sleep(0.2)
    finally:
        pool.close(); pool.join()
    left = len([t for t in tasks() if not os.path.exists(key(t[0], t[1]))])
    print(f"this call: +{done} files in {time.time() - t0:.0f}s; remaining {left}")

def status():
    ts = tasks(); n = sum(os.path.exists(key(t[0], t[1])) for t in ts)
    print(f"{n}/{len(ts)} files cached")

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'plan': make_plan()
    elif cmd == 'run': run(float(sys.argv[2]))
    else: status()
