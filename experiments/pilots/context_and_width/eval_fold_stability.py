"""Repeated negative-group splits on validation only; no retraining or per-example disclosure."""
import json
import sys
import numpy as np
from eval_robustness import ROOT,W,NAMES,read,masks,model_arrays,group_max,safer_cut,cutoff


def check(models):
    seeds=[1,2,3]
    rec,fields=read("requests"),read("score")
    m=masks(rec)
    posgroups={r["group"] for r in rec if r["label"]}
    groups=np.array([r["group"] for r in rec])
    eligible=np.array([not r["label"] and r["group"] not in posgroups for r in rec])
    names=np.unique(groups[eligible])
    rng=np.random.default_rng(669)
    folds=[]
    # Every eligible benign group is scored out of fold; attack requests remain fixed.
    for test in np.array_split(rng.permutation(names),5):
        held=eligible & np.isin(groups,test)
        train=eligible & ~held
        assert not set(groups[held]) & set(groups[train])
        folds.append((train,held))
    assert np.array_equal(sum(x[1] for x in folds),eligible)
    output=dict(eligible_requests=int(eligible.sum()),groups=len(names),fold_sizes=[int(x.sum()) for _,x in folds],
                seed=669,budget=.005,models={})
    for model in models:
        for code in NAMES:
            results={}
            raw,_=model_arrays(model,code,seeds,fields)
            req=group_max(raw,rec,"fields")
            median=group_max(np.median(raw,axis=0,keepdims=True),rec,"fields")
            for policy,z in (("base",req),("guard",req),("median",median)):
                n=len(z)
                fp=np.zeros((n,len(rec)),bool)
                recall=[]
                for cal,held in folds:
                    if policy=="guard":
                        t=safer_cut(z,rec,{"calibration":cal},.005)
                    else:
                        t=np.array([cutoff(s[cal],.005) for s in z])[:,None]
                    fp[:,held]=z[:,held]>t
                    recall.append([(z[:,m[k]]>t).mean(1) for k in ("attacks","new_source","very_long_attack")])
                recs=np.array(recall)
                test=fp[:,eligible]
                effect=np.array([np.bincount(np.unique(groups[eligible],return_inverse=True)[1],weights=x) for x in test])
                rate=100*test.mean(axis=1)
                results[policy]=dict(fp_pct=round(float(rate.mean()),3),per_seed_fp_pct=np.round(rate,3).tolist(),
                    max_group_fp=effect.max(axis=1).tolist(),groups_affected=(effect>0).sum(axis=1).tolist(),
                    mean_recall_pct=np.round(100*recs.mean(axis=(0,2)),3).tolist(),
                    unseen_per_fold_pct=np.round(100*recs[:,1,:].mean(axis=1),3).tolist())
            output["models"][model+"_"+code]=results
            print(model,code,[(k,v["fp_pct"],v["mean_recall_pct"]) for k,v in results.items()],flush=True)
    p=ROOT/("folds_"+"_".join(models)+".json")
    p.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    check(sys.argv[1:])
