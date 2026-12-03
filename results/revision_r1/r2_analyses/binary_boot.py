import json,glob,os,numpy as np
D="../../../dataset_final_for_ai"
rows=[]
for fp in sorted(glob.glob("../replay_loss/out/replay_loss_*.json")):
    d=json.load(open(fp)); fam=d["family"]; v=d["variants"]["p0.00_none_s0"]
    for k,r in v.items():
        run=k.split("/")[0]; pid=k.split("|")[1]
        mf=os.path.join(D,fam,run,"recording_metadata.json")
        sha=json.load(open(mf)).get("SHA-256","") if os.path.exists(mf) else ""
        rows.append(dict(fam=fam,run=run,pid=pid,sha=sha[:16] or f"{fam}-nohash",miss=int(r["fc_chunk"] is None)))
json.dump(rows,open("process_binary_map.json","w"))
n=len(rows); m=sum(r["miss"] for r in rows); print("procs",n,"missed",m)
from collections import defaultdict
def clus(key):
    g=defaultdict(lambda:[0,0])
    for r in rows: g[r[key]][0]+=r["miss"]; g[r[key]][1]+=1
    fn=np.array([a for a,b in g.values()]); nn=np.array([b for a,b in g.values()])
    rng=np.random.default_rng(42); idx=rng.integers(0,len(fn),(10000,len(fn)))
    s=fn[idx].sum(1)/nn[idx].sum(1)*100
    return dict(n_clusters=len(fn),point=100*fn.sum()/nn.sum(),ci=[float(np.percentile(s,2.5)),float(np.percentile(s,97.5))])
res={"note":"pooled MDR at 0.30, first chunk >= 0.30 from replay p0.00 (identical to LOFO, gate-checked); 10000 resamples seed 42",
     "process":clus("pid_uid") if False else None}
for r in rows: r["uid"]=r["run"]+r["pid"]
res={"note":res["note"],"process_level":clus("uid"),"run_level":clus("run"),"binary_level":clus("sha"),"family_level":clus("fam")}
from collections import Counter
res["binaries_per_family"]={f:len({r['sha'] for r in rows if r['fam']==f}) for f in sorted({r['fam'] for r in rows})}
json.dump(res,open("cluster_bootstrap_levels.json","w"),indent=1); print(json.dumps(res,indent=1))
