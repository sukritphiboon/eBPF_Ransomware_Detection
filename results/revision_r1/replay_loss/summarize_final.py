import json, glob, numpy as np
V=['p0.00_none_s0','p0.17_iid_s0','p0.17_burst_s0','p0.56_iid_s0','p0.56_burst_s0']
fams={}; 
for f in sorted(glob.glob('out/replay_loss_*.json')):
    J=json.load(open(f)); fams[J['family']]=J['variants']
out={'pooled':{},'per_family':{},'seed_spread':{}}
for v in V:
    n=fn=fns=0; kb=[]; kbs=[]; late=0; later=0; nd=0
    for fam,var in fams.items():
        base=var['p0.00_none_s0']; r=var[v]; n+=len(base)
        det=[k for k in base if k in r and r[k]['fc_chunk'] is not None]; fn+=len(base)-len(det)
        dets=[k for k in base if k in r and r[k]['sus_chunk'] is not None]; fns+=len(base)-len(dets)
        kb+=[r[k]['fc_bytes']/1024 for k in det]; kbs+=[r[k]['sus_bytes']/1024 for k in dets]
        for k in det:
            b=base[k]['fc_bytes']; x=r[k]['fc_bytes']
            if b is None: continue
            nd+=1
            if x>b: later+=1
            if x>10*max(b,1) and x-b>(1<<20): late+=1
    out['pooled'][v]=dict(n=n,FN=fn,MDR=100*fn/n,med_kb=float(np.median(kb)),p75_kb=float(np.percentile(kb,75)),
        FN_sus=fns,MDR_sus=100*fns/n,med_sus_kb=float(np.median(kbs)),p75_sus_kb=float(np.percentile(kbs,75)),
        n_detected_compared=nd,n_later=later,n_much_later=late)
for fam,var in fams.items():
    base=var['p0.00_none_s0']; row={}
    for v in V:
        r=var[v]; det=[k for k in base if k in r and r[k]['fc_chunk'] is not None]
        kb=[r[k]['fc_bytes']/1024 for k in det]
        row[v]=dict(n=len(base),FN=len(base)-len(det),med_kb=float(np.median(kb)) if kb else None,p75_kb=float(np.percentile(kb,75)) if kb else None)
    out['per_family'][fam]=row
for fam in ('Bert','Sodinokibi','RansomEXX'):
    try: P=json.load(open('out/partial_full_design/replay_loss_%s.json'%fam))['variants']
    except Exception: continue
    for pat in ('iid','burst'):
        for p in ('0.10','0.17'):
            ks=['p%s_%s_s%d'%(p,pat,s) for s in range(3) if 'p%s_%s_s%d'%(p,pat,s) in P]
            if len(ks)<2: continue
            vals=[]
            for k in ks:
                kb=[x['fc_bytes']/1024 for x in P[k].values() if x['fc_bytes'] is not None]; vals.append((len(P[k])-len(kb),float(np.percentile(kb,75))))
            out['seed_spread']['%s p%s %s'%(fam,p,pat)]=vals
json.dump(out,open('replay_final_summary.json','w'),indent=1)
for v,x in out['pooled'].items(): print(v,{k:(round(y,1) if isinstance(y,float) else y) for k,y in x.items()})
print('SEED',out['seed_spread'])
