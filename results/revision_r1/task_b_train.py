"""Task B: 14-fold LOFO RF + SVM for one feature variant, using cached per-process features.
Protocol copied from ML_Pipeline/evaluation/baseline_learned.main() (same splits, seed 42, class_weight=balanced,
benign caps, MDR at benign FPR<=1%).  Only the feature columns differ between variants.
Usage: python task_b_train.py <V0_old22|V1_no_path15|V2_token16>   (resumable per family)
"""
import os, sys, json, pickle, time, warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import task_b_features as tf
import task_b_extract as ex
bl = tf.bl; ROOT = tf.ROOT
warnings.filterwarnings('ignore')
variant = sys.argv[1]; names = tf.VARIANTS[variant]
out_path = os.path.join(HERE, f'task_b_results_{variant}.json')

plan = pickle.load(open(ex.PLAN, 'rb'))
load = lambda kind, f: sorted(pickle.load(open(ex.key(kind, f), 'rb')), key=lambda d: d['pid'])  # original order: pid ascending
def benign(kind, sel):
    by = {}
    for f, pid in sel: by.setdefault(f, set()).add(int(pid))
    return [d for f in by for d in load(kind, f)]
mw_by_file = {fam: {f: load('mw', f) for f in files} for fam, files in plan['mw_files'].items()}
def mat(feats):
    if not feats: return np.empty((0, len(names)))
    return np.nan_to_num(np.array([[d[k] for k in names] for d in feats], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
Xb_train, Xb_test = mat(benign('btr', plan['btr_sel'])), mat(benign('bte', plan['bte_sel']))
print(f"[{variant}] {len(names)} features | benign train {len(Xb_train)} test {len(Xb_test)}")
ulstm, wv = bl.load_refs(os.path.join(ROOT, 'ML_Pipeline', 'logs', 'lofo_merged'), os.path.join(ROOT, 'results', 'bench', 'baseline_write_rate.json'))

def train_files_for(fam):
    files = plan['mw_files'][fam]
    return train_test_split(files, test_size=0.2, random_state=bl.SEED)[0] if len(files) >= 5 else files

res = json.load(open(out_path)) if os.path.exists(out_path) else {'variant': variant, 'features': names, 'rows': [], 'fold_importances': {}}
done = {r['family'] for r in res['rows']}
t0 = time.time()
for fam in bl.FAMILIES:
    if fam in done: continue
    if time.time() - t0 > 100: print('time budget reached; rerun to continue'); break
    train_pos = [v for o in bl.FAMILIES if o != fam for f in train_files_for(o) for v in mw_by_file[o][f]]
    Xpos_tr = mat(train_pos); X_tr = np.vstack([Xpos_tr, Xb_train])
    y_tr = np.concatenate([np.ones(len(Xpos_tr)), np.zeros(len(Xb_train))])
    Xpos_te = mat([v for f in plan['mw_files'][fam] for v in mw_by_file[fam][f]])
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced', random_state=bl.SEED, n_jobs=2)
    svm = make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', random_state=bl.SEED))
    rf_p, rf_n = bl.fit_score(rf, X_tr, y_tr, Xpos_te, Xb_test); sv_p, sv_n = bl.fit_score(svm, X_tr, y_tr, Xpos_te, Xb_test)
    rf_auc, sv_auc = bl.auc(rf_p, rf_n), bl.auc(sv_p, sv_n)
    rf_m, sv_m = bl.mdr_pr_at_fpr(rf_p, rf_n, bl.FPR_TARGET), bl.mdr_pr_at_fpr(sv_p, sv_n, bl.FPR_TARGET)
    u_auc, u_mdr = ulstm[fam]
    res['rows'].append({'family': fam, 'n_malware': int(len(Xpos_te)), 'n_train_pos': int(len(Xpos_tr)),
        'rf_AUC': round(rf_auc, 4), 'svm_AUC': round(sv_auc, 4), 'ulstm_AUC': round(u_auc, 4),
        'rf_MDR': round(rf_m['MDR'], 2), 'svm_MDR': round(sv_m['MDR'], 2), 'ulstm_MDR': round(u_mdr, 2),
        'rf_P': round(rf_m['precision'], 4), 'rf_R': round(rf_m['recall'], 4), 'rf_FPR_pct': round(rf_m['fpr_actual'], 3),
        'svm_P': round(sv_m['precision'], 4), 'svm_R': round(sv_m['recall'], 4)})
    res['fold_importances'][fam] = {k: round(float(v), 4) for k, v in zip(names, rf.feature_importances_)}
    json.dump(res, open(out_path, 'w'), indent=1)
    print(f"  {fam:11s} RF AUC={rf_auc:.4f} MDR={rf_m['MDR']:5.2f}% | SVM AUC={sv_auc:.4f} MDR={sv_m['MDR']:5.2f}% | ulstm AUC={u_auc:.4f} MDR={u_mdr:5.2f}%  ({time.time()-t0:.0f}s)")

if len(res['rows']) == 14:
    R = res['rows']; mean = lambda k: round(float(np.mean([r[k] for r in R])), 4)
    res['aggregate'] = {k: mean(k) for k in ['rf_AUC', 'svm_AUC', 'ulstm_AUC', 'rf_MDR', 'svm_MDR', 'ulstm_MDR', 'rf_P', 'svm_P']}
    imp = {k: round(float(np.mean([res['fold_importances'][f][k] for f in res['fold_importances']])), 4) for k in names}
    res['rf_feature_importances_mean'] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    json.dump(res, open(out_path, 'w'), indent=1)
    print('AGGREGATE', res['aggregate'])
    if variant == 'V0_old22':   # reproduction check against the existing result file
        old = {r['family']: r for r in json.load(open(os.path.join(ROOT, 'results', 'bench', 'learned_baseline_rf_svm.json')))['per_family']}
        d_auc = max(abs(r['rf_AUC'] - old[r['family']]['rf_AUC']) for r in R); d_mdr = max(abs(r['rf_MDR'] - old[r['family']]['rf_MDR']) for r in R)
        d_sauc = max(abs(r['svm_AUC'] - old[r['family']]['svm_AUC']) for r in R); d_smdr = max(abs(r['svm_MDR'] - old[r['family']]['svm_MDR']) for r in R)
        res['reproduction_vs_existing'] = {'max_abs_diff_rf_AUC': d_auc, 'max_abs_diff_rf_MDR': d_mdr, 'max_abs_diff_svm_AUC': d_sauc, 'max_abs_diff_svm_MDR': d_smdr}
        json.dump(res, open(out_path, 'w'), indent=1); print('REPRODUCTION', res['reproduction_vs_existing'])
