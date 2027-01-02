"""Paired out-of-source and low-FP comparisons on the frozen validation inputs."""
import hashlib
import json
from itertools import combinations
import numpy as np
from byte_sequence_models import HERE
from build_context_width_splits import read,W
from eval_group_calibration import load,evaluate,masks,partial,summary,cutoff
from eval_paired_bootstrap import Curve


MODELS = ("s512_local","arch/cnn","arch/transformer","teacher512")


def intervals(records,arrays,m,replicates=500):
    """Same groups and seed draws for all models, including threshold calibration."""
    rng=np.random.default_rng(266)
    _,groups=np.unique([r["group"] for r in records],return_inverse=True)
    scores=np.stack([arrays[k][0] for k in MODELS])
    curves=[[Curve(s,m) for s in v] for v in scores]
    indices={k:np.flatnonzero(m[k]) for k in ("calibration","attacks","benign","new_source","very_long_attack")}
    cal=indices["calibration"]
    order=np.argsort(-scores[:,:,cal],axis=2)
    values=[]
    for _ in range(replicates):
        w=rng.multinomial(int(groups.max()+1),np.full(groups.max()+1,1/(groups.max()+1)))[groups]
        seed=rng.integers(3,size=3)
        ranked=np.cumsum(w[cal][order],axis=2)
        batch=[np.array([np.mean([v[j].area(w) for j in seed]) for v in curves])]
        for q in (.001,.005):
            loc=(ranked>int(w[cal].sum()*q)).argmax(axis=2)
            at=cal[np.take_along_axis(order,loc[:,:,None],axis=2)]
            hit=scores>np.take_along_axis(scores,at,axis=2)
            for k in ("attacks","benign","new_source","very_long_attack"):
                idx=indices[k]
                rate=(hit[:,:,idx]*w[idx]).sum(axis=2)/w[idx].sum()
                batch.append(100*rate[:,seed].mean(axis=1))
        values.append(batch)
    values=np.array(values)
    labels=["curve_0_to_0.005"]+[f"{k}_{q}" for q in (.001,.005) for k in ("attacks","benign","new_source","very_long_attack")]
    report={}
    for i,j in combinations(range(len(MODELS)),2):
        delta=values[:,:,j]-values[:,:,i]
        report[MODELS[j]+" minus "+MODELS[i]]=dict(zip(labels,np.round(np.quantile(delta,[.025,.5,.975],axis=0).T,3).tolist()))
    return report


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


if __name__=="__main__":
    provenance=json.loads((W/"provenance.json").read_text())
    for f in ("score.parquet","requests.parquet","fit.parquet"):
        assert provenance["stage_sha256"][f]==digest(W/f)
    records,fields=read("requests"),read("score")
    m=masks(records)
    results,arrays={},{}
    for name in MODELS:
        a=load(name,fields)
        results[name],req,target=evaluate(records,m,a)
        arrays[name]=(req,target)
    summary(results)
    curves={str(q):partial(arrays,m,q) for q in (.001,.005)}
    ci=intervals(records,arrays,m)
    speed={p.stem[4:]:json.loads(p.read_text()) for p in HERE.glob("cpu_*.json")}
    assert len(speed)==4
    report=dict(dataset_snapshot_id=provenance["dataset_snapshot_id"],parent_manifest=digest(W/"provenance.json"),
                seeds=[1,2,3],epochs=12,optim="AdamW 0.0015 OneCycle",structures="shared two-convolution byte stem; 3 residual conv blocks vs 2 transformer blocks",
                sha256={p.name:digest(p) for p in HERE.iterdir() if p.suffix in (".npy",".safetensors",".py")},
                timing="CPU single thread torch FP32, median/p90 us per field. 128 sampled fields per band, 3 passes, preprocessed input.",
                speed=speed,validation=results,curves=curves,paired_intervals=ci)
    (HERE/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,v in ci.items():
        print(k,"curve",v["curve_0_to_0.005"],"new",v["new_source_0.005"])
