"""Paired offline assessment. Calibrate only on the original designated negative groups."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from build_context_width_splits import W,read
from eval_group_calibration import masks,group_max,evaluate,cutoff,partial,rate
from eval_diagnostics import causes
from build_fullpool_ablation import sha

ROOT=W/"width"
NAMES=["natural_512","natural_1024","expanded_512","expanded_1024"]


def safer_cut(req,rows,m,q):
    """Upper 90th percentile of cutoffs from 500 resamples of entire calibration groups."""
    ids=np.flatnonzero(m["calibration"])
    _,inverse=np.unique([rows[i]["group"] for i in ids], return_inverse=True)
    n=int(inverse.max()+1)
    rng=np.random.default_rng(411)
    weights=rng.multinomial(n,np.full(n,1/n),size=500)[:,inverse]
    out=[]
    for z in req[:,ids]:
        order=np.argsort(-z)
        rank=np.cumsum(weights[:,order],axis=1)
        idx=np.argmax(rank>np.floor(q*rank[:,-1:]),axis=1)
        out.append(max(cutoff(z,q),float(np.quantile(z[order[idx]],.9,method="higher"))))
    return np.array(out)[:,None]


def transitions(before,after,mask):
    # All rates conditional on the original hit, with gained hits also shown.
    started=(before & mask).sum(axis=1)
    lost=(before & ~after & mask).sum(axis=1)
    gained=(~before & after & mask).sum(axis=1)
    return {"n":int(mask.sum()),"original_hits":started.tolist(),"lost":lost.tolist(),"gained":gained.tolist(),
            "loss_among_hits_pct":round(100*float(lost.sum()/started.sum()),3) if started.sum() else None}


def policy(scores,paired,rec,m,sample_len,q,guard=False):
    requests=group_max(scores,rec,"fields")
    target=group_max(scores,rec,"targets")
    th=safer_cut(requests,rec,m,q) if guard else np.array([cutoff(v[m["calibration"]],q) for v in requests])[:,None]
    hits=requests>th
    original=paired[:,::2]>th
    modified=paired[:,1::2]>th
    results={k:rate(hits,m[k]) for k in ("attacks","benign","natural_benign","hard_benign","new_source","novel","very_long_attack","long_attack","long_benign")}
    results["direct"]=rate(target>th,m["attacks"])
    results["long_direct"]=rate(target>th,m["very_long_attack"])
    results["per_source"]={}
    for name in ("http_tarpit","indonesia_web_logs","internet_noise"):
        sel=m["attacks"]&np.array([r["source"]==name for r in rec])
        results["per_source"][name]=rate(hits,sel)
    results["pairs"]={k:transitions(original,modified,mask) for k,mask in (
        ("all",sample_len>=0),("over128",sample_len>128),("over512",sample_len>512))}
    results["thresholds"]=th[:,0].tolist()
    results["fp_group_count"]=[len(set(r["group"] for r,x in zip(rec,z&m["benign"]) if x)) for z in hits]
    return results,hits


def model_arrays(model,code,seeds,fields):
    k,width=code.split("_")
    if model=="student":
        path=W/("fullpool" if width=="512" else "window1024")
        scores=np.stack([np.load(path/f"{k}_{seed}.npy") for seed in seeds])
    else:
        scores=np.stack([np.load(ROOT/f"teacher_{code}_{seed}.npy") for seed in seeds])
    pairs=np.stack([np.load(ROOT/f"{model}_{code}_{seed}_pairs.npy") for seed in seeds])
    assert np.array_equal(np.isfinite(scores),np.tile([x["active"] for x in fields],(len(seeds),1)))
    assert np.isfinite(pairs).all()
    return scores,pairs


def analyze(models,seeds):
    rec=read("requests")
    fields=read("score")
    m=masks(rec)
    pairs=read("width/pairs")
    sample_len=np.array([r["length"] for r in pairs[1::2]])
    lengths=np.array([r["length"] for r in rec])
    meta=json.loads((ROOT/"pairs.json").read_text())
    assert len(sample_len)==meta["paired"]
    result,arrays,hits={}, {}, {}
    for model in models:
        for code in NAMES:
            label=model+"_"+code
            x,y=model_arrays(model,code,seeds,fields)
            assert y.shape[1]==len(pairs)
            d,requests,target=evaluate(rec,m,x)
            arrays[label]=requests,target
            methods={"individual":(x,y,False),"group_guard":(x,y,True)}
            if len(seeds)==3:
                methods["median"]=(np.median(x,axis=0,keepdims=True),np.median(y,axis=0,keepdims=True),False)
            res={"validation":d,"fp":causes(rec,fields,m,x)}
            for name,(a,b,guard) in methods.items():
                res[name]={}
                for q in (.001,.005):
                    measures,hit=policy(a,b,rec,m,sample_len,q,guard)
                    res[name][str(q)]=measures
                    if name=="individual":
                        assert measures["attacks"]==d[str(q)]["attacks"]
                        hits[label,q]=hit
            result[label]=res
    changes={}
    for model in models:
        for pool in ("natural","expanded"):
            prefix=model+"_"+pool
            for q in (.001,.005):
                prev,nxt=(hits[prefix+"_"+w,q] for w in ("512","1024"))
                changes[prefix+":"+str(q)]={k:transitions(prev,nxt,mask) for k,mask in (
                    ("all",m["attacks"]),("new",m["new_source"]),("over512",m["very_long_attack"]),
                    ("513_to_1024",m["attacks"]&(lengths>512)&(lengths<=1024)),
                    ("over1024",m["attacks"]&(lengths>1024)),("false_alarms",m["benign"]))}
    curves={str(q):partial(arrays,m,q) for q in (.001,.005)}
    out=dict(dataset_snapshot_id="20261231_v3.4",seeds=seeds,paired_validation=meta,conditions=result,changes=changes,curves=curves)
    return out


def show(out):
    for q in ("0.001","0.005"):
        print(q,"recall, false alarms, unseen, >512B, paired loss %, paired >128B loss %, low-FP recall")
        for k,v in out["conditions"].items():
            x=v["individual"][q]
            print(k,*(x[g]["pct"] for g in ("attacks","benign","new_source","very_long_attack")),
                  x["pairs"]["all"]["loss_among_hits_pct"],x["pairs"]["over128"]["loss_among_hits_pct"],out["curves"][q][k]["attacks"]["pct"])


if __name__=="__main__":
    models=sys.argv[1].split(",")
    seeds=[int(x) for x in sys.argv[2:]] or [1,2,3]
    out=analyze(models,seeds)
    show(out)
    name="_".join(models)+"_"+"".join(map(str,seeds))
    (ROOT/f"analysis_{name}.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
