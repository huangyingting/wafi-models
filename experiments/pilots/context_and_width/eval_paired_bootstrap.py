"""Paired bootstrap over validation groups and random seeds; re-fit each operating point."""
import json
import sys
import numpy as np
from eval_group_calibration import VARIANTS, masks, group_max, load, read, W, low_fpr_curve


class Curve:
    def __init__(self,score,m):
        self.neg=np.flatnonzero(m["benign"])
        self.pos=np.flatnonzero(m["attacks"])
        self.pos=self.pos[np.argsort(-score[self.pos])]
        cuts,self.idx=np.unique(-score[self.neg],return_inverse=True)
        self.left=np.searchsorted(-score[self.pos],cuts,side="left")
        self.right=np.searchsorted(-score[self.pos],cuts,side="right")
        assert np.isclose(self.area(np.ones(len(score),dtype=int)),low_fpr_curve(score[self.neg],score[self.pos],.005))

    def area(self,w):
        pos=np.r_[0,w[self.pos].cumsum()]
        steps=np.bincount(self.idx,weights=w[self.neg],minlength=len(self.left))
        ends=steps.cumsum()
        cap=ends[-1]*.005
        n=1+int(np.searchsorted(ends,cap))
        used=np.minimum(cap-np.r_[0,ends[:n-1]],steps[:n])
        before=pos[self.left[:n]]
        same=pos[self.right[:n]]-before
        return float(100*(used*(before+.5*same*used/np.maximum(1,steps[:n]))).sum()/cap/pos[-1])


def summarize(rows, fields, variants, repeats=500):
    m=masks(rows)
    _,group=np.unique([r["group"] for r in rows],return_inverse=True)
    parts={k:np.flatnonzero(m[k]) for k in ("calibration","benign","attacks","long_attack","very_long_attack","novel","new_source")}
    scores=np.stack([group_max(load(k,fields),rows,"fields") for k in variants])
    curves=[[Curve(s,m) for s in v] for v in scores]
    rng=np.random.default_rng(332)
    order={k:np.argsort(-scores[:,:,i],axis=2) for k,i in parts.items() if k in ("calibration","benign")}
    out={k:[] for k in ("calibrated","within_budget_roc")}
    auc=[]
    n=group.max()+1
    for _ in range(repeats):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[group]
        seed=rng.integers(3,size=3)
        auc.append([np.mean([v[k].area(w) for k in seed]) for v in curves])
        for part,task in (("calibration","calibrated"),("benign","within_budget_roc")):
            idx=parts[part]
            # Weighted order statistic; never split ties to manufacture the desired FPR.
            cum=np.cumsum(w[idx][order[part]],axis=2)
            k=(cum>int(w[idx].sum()*.005)).argmax(axis=2)
            cutoff=idx[np.take_along_axis(order[part],k[:,:,None],axis=2)]
            passed=scores>np.take_along_axis(scores,cutoff,axis=2)
            values=[]
            for field in ("attacks","benign","long_attack","very_long_attack","novel","new_source"):
                ids=parts[field]
                rate=(passed[:,:,ids]*w[ids]).sum(axis=2)/w[ids].sum()
                values.append(rate[:,seed].mean(axis=1))
            out[task].append(values)
    report={}
    for name,raw in out.items():
        report[name]={}
        for new,old in ((1,0),(2,0),(3,1),(3,2),(4,3),(4,1)):
            if new>=len(variants):
                continue
            key=f"{variants[new]} - {variants[old]}"
            diff=(np.array(raw)[:,:,new]-np.array(raw)[:,:,old])*100
            ci=np.round(np.quantile(diff,[.025,.5,.975],axis=0),3)
            report[name][key]=dict(zip(("attacks","benign","long_attack","very_long_attack","novel","new_source"),ci.T.tolist()))
            print(name,key,"recall",ci[:,0],"FP",ci[:,1],"long",ci[:,2])
    report["mean_recall_0_to_0.005"]={}
    for new,old in ((1,0),(2,0),(3,1),(3,2),(4,3),(4,1)):
        if new<len(variants):
            diff=np.array(auc)[:,new]-np.array(auc)[:,old]
            key=f"{variants[new]} - {variants[old]}"
            report["mean_recall_0_to_0.005"][key]=np.round(np.quantile(diff,[.025,.5,.975]),3).tolist()
    print("low-FP area",report["mean_recall_0_to_0.005"])
    return report


if __name__=="__main__":
    variants=sys.argv[1:] or VARIANTS
    report=summarize(read("requests"),read("score"),variants,500 if not sys.argv[1:] else 50)
    if not sys.argv[1:]:
        (W/"intervals.json").write_text(json.dumps(report,indent=2)+"\n")
