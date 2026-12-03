"""Task A: operating points from saved LOFO per-process scores.
Reads ML_Pipeline/logs/lofo_merged/<Family>.json (labels, probs) and writes
results/revision_r1/task_a_operating_points.json. Read-only on all inputs.
"""
import json, glob, os, statistics
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
LOG = os.path.join(ROOT, 'ML_Pipeline', 'logs', 'lofo_merged')
fams = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LOG, '*.json'))
              if 'per_process' not in p)
data = {f: json.load(open(os.path.join(LOG, f + '.json'))) for f in fams}
strat = {r['family']: r for r in json.load(open(os.path.join(ROOT, 'results', 'family_encryption_strategy.json')))}

def conf(L, P, t):
    tp = fp = fn = tn = 0
    for y, p in zip(L, P):
        pr = p >= t
        if y and pr: tp += 1
        elif y: fn += 1
        elif pr: fp += 1
        else: tn += 1
    return dict(TP=tp, FP=fp, FN=fn, TN=tn)

def rates(c):
    tp, fp, fn, tn = c['TP'], c['FP'], c['FN'], c['TN']
    return dict(c, Precision=tp/(tp+fp) if tp+fp else None, FPR=fp/(fp+tn) if fp+tn else None,
                Recall=tp/(tp+fn) if tp+fn else None, MDR=fn/(tp+fn) if tp+fn else None)

def pool(group, t):
    c = dict(TP=0, FP=0, FN=0, TN=0)
    for f in group:
        cc = conf(data[f]['labels'], data[f]['probs'], t)
        for k in c: c[k] += cc[k]
    return rates(c)

def mean_mdr(group, t):
    v = []
    for f in group:
        r = rates(conf(data[f]['labels'], data[f]['probs'], t))
        if r['MDR'] is not None: v.append(r['MDR'])
    return statistics.mean(v)

# MBD3 at 0.30 from the existing per-process export
mbd3 = {}
allkb = []
for f in fams:
    j = json.load(open(os.path.join(LOG, f'per_process_mbd3_{f}.json')))
    mbd3[f] = j['p75_kb']
    allkb += [x for x in j['per_process_mbd3_kb'] if x is not None]  # None = missed process (FN)
allkb.sort()
def p75(v):
    k = (len(v)-1)*0.75; lo = int(k); hi = min(lo+1, len(v)-1)
    return v[lo] + (v[hi]-v[lo])*(k-lo)

out = {'notes': {
    'unit': 'per process; prob = max over chunks (lofo_pipeline._evaluate_full)',
    'MDR_pooled': 'FN/(TP+FN) over all 14 folds pooled; MDR_mean_of_families = unweighted mean of per-family MDR',
    'MBD3': 'only available at 0.30 (per_process_mbd3_*.json). Other thresholds need chunk-level re-run: see task_a_mbd3_rerun.',
    'stage2': 'not recomputable from saved scores; copied from results/bench/f1_after_stage2.json'}}
out['sanity_check_vs_table4'] = dict(expected=dict(TP=461, FP=193), got=pool(fams, 0.30))
out['per_family_matches_stored_metrics_at_0.30'] = all(
    (conf(data[f]['labels'], data[f]['probs'], 0.30)['TP'], conf(data[f]['labels'], data[f]['probs'], 0.30)['FP'],
     conf(data[f]['labels'], data[f]['probs'], 0.30)['FN']) ==
    (data[f]['metrics']['TP'], data[f]['metrics']['FP'], data[f]['metrics']['FN']) for f in fams)

ops = {}
for name, t in [('a_stage1_0.30', 0.30), ('b_stage1_0.85', 0.85)]:
    ops[name] = dict(pooled=pool(fams, t), MDR_mean_of_families=mean_mdr(fams, t),
                     MBD3_P75_KB_per_family=mbd3 if t == 0.30 else None,
                     MBD3_P75_KB_pooled=p75(allkb) if t == 0.30 else None)
s2 = json.load(open(os.path.join(ROOT, 'results', 'bench', 'f1_after_stage2.json')))['rows']
tp = sum(r['TP'] for r in s2); fn = sum(r['FN'] for r in s2)
fp_lofo = sum(r['FP_LOFO'] for r in s2); meas = sum(r['FP_measured'] for r in s2); sup = sum(r['FP_suppressed'] for r in s2)
fcons = sum(r['FP_cons'] for r in s2); fopt = sum(r['FP_opt'] for r in s2)
ops['c_stage2_from_existing_file'] = dict(
    TP=tp, FN=fn, FP_LOFO=fp_lofo, FP_replayed_and_measured=meas, FP_suppressed_of_measured=sup,
    FP_remaining_conservative=fcons, FP_remaining_optimistic=fopt,
    Precision_conservative=tp/(tp+fcons), Precision_optimistic=tp/(tp+fopt),
    note='conservative: FPs not replayed are assumed to remain; optimistic: assumed suppressed. Not an independent test (heuristics built from the same benign FPs).')
out['operating_points'] = ops

ths = [round(0.05*i, 2) for i in range(2, 20)]
out['sweep_pooled'] = [dict(threshold=t, **pool(fams, t), MDR_mean_of_families=mean_mdr(fams, t)) for t in ths]

single = [f for f in fams if strat[f]['n_hashes'] == 1]
multi = [f for f in fams if strat[f]['n_hashes'] > 1]
unk = [f for f in fams if strat[f]['n_hashes'] < 1]
out['binary_split'] = dict(
    groups=dict(single_binary=single, multi_binary={f: strat[f]['n_hashes'] for f in multi}, unknown_hash_count=unk),
    results={g: {str(t): dict(pooled=pool(fl, t), MDR_mean_of_families=mean_mdr(fl, t)) for t in (0.30, 0.85)}
             for g, fl in [('single_binary', single), ('multi_binary', multi), ('unknown_hash_count', unk)]},
    per_family={f: {str(t): rates(conf(data[f]['labels'], data[f]['probs'], t)) for t in (0.30, 0.85)} for f in fams})
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'task_a_operating_points.json'), 'w'), indent=1)
print('written; sanity:', out['sanity_check_vs_table4']['got'], 'per-family match:', out['per_family_matches_stored_metrics_at_0.30'])
print('MBD3 pooled P75 KB @0.30:', ops['a_stage1_0.30']['MBD3_P75_KB_pooled'])
print('MDR mean-of-families @0.30:', ops['a_stage1_0.30']['MDR_mean_of_families'], '@0.85:', ops['b_stage1_0.85']['MDR_mean_of_families'])
