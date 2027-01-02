"""Validation only. Calibrate maxima on disjoint benign groups, not individual fields."""
import json
import sys
import numpy as np
from build_context_width_splits import W, LANG, read


VARIANTS = ("s128","s128_local","s512","s512_local","teacher512")


def cutoff(scores, budget):
    i = int(len(scores)*budget)
    return float(np.sort(scores)[::-1][i])


def group_max(scores, rows, key):
    flat = np.array([i for r in rows for i in r[key]],dtype=np.int64)
    index = np.repeat(np.arange(len(rows)),[len(r[key]) for r in rows])
    out = np.full((len(scores),len(rows)),-np.inf)
    for a,b in zip(out,scores):
        np.maximum.at(a,index,b[flat])
    return out


def rate(x, mask):
    assert mask.any()
    means = x[:,mask].mean(axis=1)*100
    return dict(n=int(mask.sum()), pct=round(float(means.mean()),3),
                counts=x[:,mask].sum(axis=1).tolist(), per_seed=np.round(means,3).tolist())


def masks(rows):
    a = np.array([r["label"]==1 for r in rows])
    cal = np.array([r["calibration"] for r in rows])
    b = ~a & ~cal
    sizes = np.array([r["length"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    return dict(calibration=cal, benign=b, attacks=a, hard_benign=b & np.array([r["hard"] for r in rows]),
                natural_benign=b & np.array([r["source"]=="openappsec_legit" for r in rows]),
                long_benign=b & (sizes>128), long_attack=a & (sizes>128), very_long_attack=a & (sizes>512),
                short_attack=a & (sizes<=128), novel=a & np.array([r["novel"] for r in rows]),
                new_source=a & np.array([r["source"] in ("internet_noise","indonesia_web_logs","http_tarpit") for r in rows]),
                **{k:a & (fam==k) for k in [*LANG,"multi"]})


def evaluate(rows, masks, scores):
    req = group_max(scores,rows,"fields")
    truth = group_max(scores,rows,"targets")
    assert (truth<=req).all()
    result = {}
    for q in (.001,.005):
        threshold = np.array([cutoff(s[masks["calibration"]],q) for s in req])[:,None]
        hit = req>threshold
        direct = truth>threshold
        assert (hit[:,masks["calibration"]].mean(axis=1)<=q).all()
        d = {name:rate(hit,m) for name,m in masks.items() if m.any()}
        d["target"] = rate(direct,masks["attacks"])
        d["only_other_field"] = rate(hit & ~direct,masks["attacks"])
        d["direct_long"] = rate(direct,masks["long_attack"])
        d["target_by_family"] = {k:rate(direct,masks[k]) for k in LANG}
        d["macro"] = round(float(np.mean([d[k]["pct"] for k in LANG])),3)
        d["cutoff_logits"] = threshold[:,0].tolist()
        # Retrospective ROC on the evaluation side: *not* the deployment threshold.
        at = np.array([cutoff(s[masks["benign"]],q) for s in req])[:,None]
        d["roc"] = {name:rate(req>at,masks[name]) for name in ("attacks","benign","novel","new_source","long_attack")}
        d["roc"]["direct"]=rate(truth>at,masks["attacks"])
        result[str(q)]=d
    return result,req,truth


def low_fpr_curve(neg, pos, budget):
    """Area under the empirical ROC up to `budget`, divided by budget, with linear interpolation at ties."""
    cap=len(neg)*budget
    cuts,steps=np.unique(-neg,return_counts=True)
    ends=steps.cumsum()
    n=1+int(np.searchsorted(ends,cap))
    left=np.r_[0,ends[:n-1]]
    used=np.minimum(steps[:n],cap-left)
    order=np.sort(-pos)
    before=np.searchsorted(order,cuts[:n],side="left")
    same=np.searchsorted(order,cuts[:n],side="right")-before
    return float(100*(used*(before+.5*same*used/steps[:n])).sum()/cap/len(pos))


def partial(results, m, budget):
    report={}
    for name,(req,truth) in results.items():
        metrics={}
        for k in ("attacks","novel","new_source","long_attack","very_long_attack","direct"):
            vals=[low_fpr_curve(z[m["benign"]],t[m["attacks"] if k=="direct" else m[k]],budget)
                  for z,t in zip(req,truth if k=="direct" else req)]
            metrics[k]=dict(pct=round(float(np.mean(vals)),3),per_seed=np.round(vals,3).tolist())
        report[name]=metrics
    return report


def load(name, fields):
    a = np.stack([np.load(W/f"{name}_{i}.npy") for i in (1,2,3)])
    assert a.shape==(3,len(fields)) and not np.isnan(a).any()
    assert np.array_equal(np.isfinite(a), np.tile([r["active"] for r in fields], (3,1)))
    return a


def summary(result):
    for q in ("0.001","0.005"):
        print("budget",q,"| recall, observed FP, natural FP, labelled target, long recall, long FP, novel, unseen, macro, ROC recall")
        for name,r in result.items():
            d=r[q]
            print(f"{name:18}",*(f"{d[k]['pct']:6.2f}" for k in ("attacks","benign","natural_benign","target","long_attack","long_benign","novel","new_source")),d["macro"],d["roc"]["attacks"]["pct"])


if __name__=="__main__":
    rows,fields=read("requests"),read("score")
    m=masks(rows)
    result, arrays={},{}
    for name in sys.argv[1:] or VARIANTS:
        result[name],req,targets=evaluate(rows,m,load(name,fields))
        arrays[name]=(req,targets)
    summary(result)
    matched={str(b):partial(arrays,m,b) for b in (.001,.005)}
    for key,d in matched.items():
        print("Mean recall over ROC from 0 to",key)
        for k,v in d.items():
            print(k,"recall",v["attacks"]["pct"],"direct",v["direct"]["pct"],"long",v["long_attack"]["pct"])
    if not sys.argv[1:]:
        (W/"performance.json").write_text(json.dumps(result,indent=2)+"\n")
        (W/"curves.json").write_text(json.dumps(matched,indent=2)+"\n")
