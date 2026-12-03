import json, numpy as np
r=json.load(open("rename_stats.json"))
fams=sorted(r); out={"note":"0.30 first-cross detection (LOFO evaluation rule); 'visible writes' = at least one WRITE event of the process recorded by the sensor; 'before detection' = events up to the end of the first chunk with prob>=0.30","per_family":{},"strata":{}}
def summ(xs):
    det=[x for x in xs if x["fc"]]; n=len(xs)
    rb=[x["fc"]["renames_before"] for x in det]; wb=[x["fc"]["writes_before"] for x in det]
    return dict(n=n,detected=len(det),missed=n-len(det),MDR=100*(n-len(det))/n if n else None,
        renames_before_median=float(np.median(rb)) if rb else None, renames_before_p75=float(np.percentile(rb,75)) if rb else None,
        renames_before_max=int(max(rb)) if rb else None, renames_before_total=int(sum(rb)),
        writes_before_median=float(np.median(wb)) if wb else None,
        det_with_zero_writes_before=sum(1 for v in wb if v==0),
        total_renames_median=float(np.median([x["n_rename"] for x in xs])) if xs else None,
        total_writes_median=float(np.median([x["n_write"] for x in xs])) if xs else None)
allx=[]
for f in fams:
    xs=list(r[f].values()); allx+=xs
    vis=[x for x in xs if x["n_write"]>0]; nov=[x for x in xs if x["n_write"]==0]
    out["per_family"][f]=dict(all=summ(xs),visible_writes=summ(vis),no_visible_writes=summ(nov))
vis=[x for x in allx if x["n_write"]>0]; nov=[x for x in allx if x["n_write"]==0]
out["strata"]=dict(all=summ(allx),visible_writes=summ(vis),no_visible_writes=summ(nov))
# processes detected with zero writes seen before detection (MBD3 = 0 not meaningful)
out["detected_before_any_visible_write"]={f:sum(1 for x in r[f].values() if x["fc"] and x["fc"]["writes_before"]==0) for f in fams}
json.dump(out,open("rename_stratification.json","w"),indent=1)
print(json.dumps(out["strata"],indent=1))
for f in fams:
    a=out["per_family"][f]
    print(f"{f:11s} n={a['all']['n']:3d} vis={a['visible_writes']['n']:3d} novis={a['no_visible_writes']['n']:3d} missed_vis={a['visible_writes']['missed']} missed_novis={a['no_visible_writes']['missed']} det0w={out['detected_before_any_visible_write'][f]} ren_before_med={a['all']['renames_before_median']} p75={a['all']['renames_before_p75']} max={a['all']['renames_before_max']} totren_med={a['all']['total_renames_median']} totw_med={a['all']['total_writes_median']}")

# ---- stratum by whether encryption writes are visible: WRITE events >= RENAME events (ratio>=1)
# vs rename-dominant (WRITE/RENAME < 0.01). Observed gap: max 0.0011 vs min 1.106, no process in between.
bm={(x["run"]+"|"+x["pid"]):x["sha"] for x in json.load(open("process_binary_map.json"))}
def ratio(x): return x["n_write"]/max(1,x["n_rename"])
S={"rename_dominant":[], "writes_visible":[]}
between=[]
mf=json.load(open("matched_fpr_and_boot.json"))["per_fold"]
for f in fams:
    for k,x in r[f].items():
        q=ratio(x); x=dict(x,fam=f,key=k,sha=bm[k.split("/")[0]+"|"+k.split("|")[1]])
        if q<1: S["rename_dominant"].append(x)
        elif q>=1: S["writes_visible"].append(x)
        else: between.append(x)
def p75(xs):
    b=[x["fc"]["write_bytes_before"]/1024 for x in xs if x["fc"]]
    return float(np.percentile(b,75)) if b else None
res2={"definition":"rename_dominant: WRITE/RENAME < 1 (all but one process < 0.0011); writes_visible: WRITE/RENAME >= 1 (min 1.106)","n_between":len(between)}
for s,xs in S.items():
    d=summ(xs); d["MBD3_P75_KB_first_cross"]=p75(xs)
    d["families"]={f:sum(1 for x in xs if x["fam"]==f) for f in fams if any(x["fam"]==f for x in xs)}
    d["binaries"]=len({x["sha"] for x in xs})
    res2[s]=d
out["strata_by_write_visibility"]=res2
json.dump(out,open("rename_stratification.json","w"),indent=1)
print(json.dumps(res2,indent=1))
