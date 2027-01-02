"""Report calibrated operating points separately from matched-FPR validation diagnostics."""
import csv,json,pickle
import numpy as np
from pack_request_tokens import P,OLD,sha

with (OLD/"local_rows.bin").open("rb") as f:
    rows=[r for r in pickle.load(f)[0] if not r["train"]]
with np.load(P/"val.npz") as data:
    one=data["n"]==1
    a=data["y"].astype(bool)
    assert np.array_equal(a,[bool(r["label"]) for r in rows])
cal=np.array([r["cal"] for r in rows])
b=~a & ~cal
unseen=a & np.array([r["source"] in ("internet_noise","http_tarpit","indonesia_web_logs") for r in rows])
long=a & np.array([r["long"] for r in rows])
assert [int(x.sum()) for x in (a,b,cal,unseen,long)]==[1415,13251,7083,408,71]
paths={m:P/(m+".npy") for m in ("blocked","full","nohost")}
paths.update({m:OLD/(m+"_scores.npy") for m in ("transformer_attention","cnn_syntax_pool","cnn_syntax_attention")})
scores=np.stack([np.load(p) for p in paths.values()])
assert np.isfinite(scores).all() and scores.shape==(len(paths),len(rows))
groups=np.array([r["group"] for r in rows],dtype=object)


def compare(selection,q,bootstrap):
    neg=b&selection;pos=a&selection
    labels={"fpr":neg,"recall":pos,"unseen":unseen&selection,"long_miss":long&selection,
            "low_similarity":pos&np.array([r["novel"] for r in rows])}
    t=np.sort(scores[:,cal],axis=1)[:,::-1][:,int(q*cal.sum()),None]
    hit=scores>t
    assert (hit[:,cal].mean(1)<=q).all()
    _,gi=np.unique(groups,return_inverse=True)
    order=np.argsort(-scores[:,neg],axis=1)
    nz=np.take_along_axis(scores[:,neg],order,axis=1)
    groupn=gi[neg][order]
    n=int(gi.max())+1
    subsets=np.asarray([z[pos] for z in list(labels.values())[1:]])
    counts=subsets.sum(1)
    def matched(weights,k):
        wn=weights[groupn[:k]]
        at=wn.sum(1)*q
        cut=nz[np.arange(k),(wn.cumsum(1)>at[:,None]).argmax(1),None]
        share=(at-(wn*(nz[:k]>cut)).sum(1))/(wn*(nz[:k]==cut)).sum(1)
        assert ((share>=0)&(share<=1)).all()
        z=scores[:k,pos]
        wp=subsets*weights[gi[pos]]
        m=((z>cut)+share[:,None]*(z==cut))@wp.T/np.maximum(wp.sum(1),1)
        m[:,2]=1-m[:,2]
        return 100*m
    base=matched(np.ones(n,dtype=int),len(scores))
    results={}
    for j,name in enumerate(paths):
        info=dict(calibration_cutoff=float(t[j,0]))
        for i,(label,mask) in enumerate(labels.items()):
            h=(~hit[j] if label=="long_miss" else hit[j])[mask]
            info[label]=dict(n=int(h.size),count=int(h.sum()),pct=round(float(100*h.mean()),4),
                             matched_pct=round(float(base[j,i-1] if i else 100*q),4))
        results[name]=info
    if bootstrap:
        rng=np.random.default_rng(921)
        sims=np.stack([matched(np.bincount(rng.integers(n,size=n),minlength=n),3) for _ in range(1000)])
        for j,i in [(1,0),(2,1)]:
            ci=np.percentile(sims[:,j]-sims[:,i],[2.5,97.5],axis=0)
            results[list(paths)[j]]["delta_pp_vs_"+list(paths)[i]]={
                label:dict(delta=round(float(base[j,z]-base[i,z]),3),ci95=ci[:,z].round(3).tolist())
                for z,label in enumerate(list(labels)[1:]) if z!=2 or counts[z]>=50}
    return results


if __name__=="__main__":
    d=dict(dataset_snapshot_id="20261231_v3.4",seed=71,design=json.loads((P/"design.json").read_text()),
           arch="2 blocks, 32 dimensions, 4 heads, RoPE. One mean/max readout per window. 4 epochs, 790 optimizer steps, request supervision.",
           policy="Same global threshold from 7083 held-out benign calibration requests. matched_pct = retrospective ROC at equal FPR WITHIN each slice, not deployable. Group bootstrap 1000 resamples.",
           pairs="0 opposite labels with identical value multisets. No causal claim about relations.",
           timings="Single-thread CPU FP32 at structured field input, 120 short and 48 long requests. No HTTP parsing. Blocked uses dense masks.",
           hashes={p.name:sha(p) for p in [*paths.values(),*P.glob("*.py"),*P.glob("*.safetensors"),P/"vocab.json"]},
           cpu={name:json.loads((P/f"cpu_{name}.json").read_text()) for name in ("blocked","full","nohost") if (P/f"cpu_{name}.json").exists()})
    out=[]
    for scope,mask in (("all",a|b),("single",one),("multi",~one)):
        d[scope]={}
        for q in (.005,.001):
            part=compare(mask,q,scope!="multi" and q==.005)
            d[scope][str(q)]=part
            for name,r in part.items():
                out.append([scope,q,name,*[r[k]["pct"] for k in ("fpr","recall","unseen","long_miss")],
                            *[r[k]["matched_pct"] for k in ("recall","unseen","long_miss")]])
                if q==.005:print(out[-1],flush=True)
    (P/"report.json").write_text(json.dumps(d,indent=2,allow_nan=False))
    with (P/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scope","budget","model","fpr","recall","unseen","long_miss","matched_recall","matched_unseen","matched_long_miss"])
        w.writerows(out)
