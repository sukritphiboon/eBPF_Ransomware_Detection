import json, numpy as np, os
L="../../../ML_Pipeline/logs/lofo_merged"
F=["Akira","Bert","BlackBasta","Guunra","HelloKitty","IceFire","Lockbit","Monti","Nitrogen","RAWorld","RansomEXX","Royal","Sodinokibi","SougoLock"]
out={"method":"thr=np.quantile(benign_probs,0.99) per fold; TP=pos>=thr, FN=pos<thr, FP=neg>=thr (identical to ML_Pipeline/evaluation/baseline_learned.mdr_pr_at_fpr)","per_fold":{}}
P=dict(TP=0,FN=0,FP=0,NB=0); fam_fn={}; fam_n={}
for f in F:
    m=json.load(open(f"{L}/{f}.json")); y=np.array(m["labels"]); p=np.array(m["probs"])
    pos,neg=p[y==1],p[y==0]; thr=float(np.quantile(neg,0.99))
    tp=int((pos>=thr).sum()); fn=int((pos<thr).sum()); fp=int((neg>=thr).sum())
    # also fixed 0.30 for reference
    tp3=int((pos>=0.3).sum()); fp3=int((neg>=0.3).sum())
    out["per_fold"][f]=dict(n_mal=len(pos),n_benign=len(neg),thr=thr,TP=tp,FN=fn,FP=fp,MDR=100*fn/len(pos),
        precision=tp/(tp+fp) if tp+fp else None,FPR=100*fp/len(neg),at030=dict(TP=tp3,FN=len(pos)-tp3,FP=fp3))
    P["TP"]+=tp;P["FN"]+=fn;P["FP"]+=fp;P["NB"]+=len(neg)
pf=out["per_fold"]
out["pooled"]=dict(**P,MDR=100*P["FN"]/(P["TP"]+P["FN"]),precision=P["TP"]/(P["TP"]+P["FP"]),FPR=100*P["FP"]/P["NB"],
   MDR_mean_of_families=float(np.mean([v["MDR"] for v in pf.values()])),
   precision_mean_of_folds=float(np.mean([v["precision"] for v in pf.values() if v["precision"] is not None])))
# family-cluster bootstrap at 0.30 (pooled MDR) and at matched point
rng=np.random.default_rng(42); B=10000
def boot(key):
    fn=np.array([pf[f][key]["FN"] if key else pf[f]["FN"] for f in F]); n=np.array([pf[f]["n_mal"] for f in F])
    idx=rng.integers(0,len(F),(B,len(F))); pooled=fn[idx].sum(1)/n[idx].sum(1)*100
    macro=(fn/n*100)[idx].mean(1)
    return dict(point_pooled=100*fn.sum()/n.sum(),ci_pooled=[float(np.percentile(pooled,2.5)),float(np.percentile(pooled,97.5))],
                point_macro=float((fn/n*100).mean()),ci_macro=[float(np.percentile(macro,2.5)),float(np.percentile(macro,97.5))])
out["family_cluster_bootstrap"]={"n_resamples":B,"seed":42,"percentile":"2.5/97.5","at_0.30":boot("at030"),"at_matched_FPR1":boot(None)}
json.dump(out,open("matched_fpr_and_boot.json","w"),indent=1)
for f,v in pf.items(): print(f"{f:11s} nb={v['n_benign']} thr={v['thr']:.4g} FN={v['FN']}/{v['n_mal']} FP={v['FP']} MDR={v['MDR']:.1f} prec={v['precision']}")
print(out["pooled"]); print(json.dumps(out["family_cluster_bootstrap"],indent=0))
