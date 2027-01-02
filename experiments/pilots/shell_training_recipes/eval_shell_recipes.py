"""Paired comparisons for the single-seed Shell training methods. Do not select on exams."""
import csv,random
from train_shell_loss_recipes import *
from train_shell_field_encoder import parts,tensorize

names=["base","hard","rank","mask","focal","continue","joint","joint_targets","mask_continue","mask_joint"]


def folds(rows,z,q):
    groups=np.array([r["group"] for r in rows],dtype=object)
    a=np.array([bool(r["label"]) for r in rows])
    unseen=a&np.array([r["source"] in ("internet_noise","http_tarpit","indonesia_web_logs") for r in rows])
    long=a&np.array([r["long"] for r in rows])
    eligible=~np.isin(groups,np.unique(groups[a]))
    eligible_groups=np.unique(groups[eligible])
    splits=np.array_split(np.random.default_rng(669).permutation(eligible_groups),5)
    fps=np.zeros_like(z,dtype=bool)
    tprs=[]
    seen=np.zeros(len(rows),int)
    for g in splits:
        test=eligible & np.isin(groups,g)
        train=eligible & ~test
        assert not set(groups[test])&set(groups[train])
        t=np.sort(z[:,train],axis=1)[:,::-1][:,int(q*train.sum()),None]
        fps[:,test]=z[:,test]>t
        seen[test]+=1
        tprs.append(np.stack([(z[:,a]>t).mean(1),(z[:,unseen]>t).mean(1),(z[:,long]<=t).mean(1)],axis=1))
    assert np.array_equal(seen,eligible)
    result=np.column_stack([fps[:,eligible].mean(1),np.mean(tprs,axis=0)])
    return dict(groups=len(eligible_groups),n=int(eligible.sum()),models={k:dict(zip(
        ["fpr","recall","unseen","long_miss"],(100*v).round(4).tolist())) for k,v in zip(names,result,strict=True)})


@torch.inference_mode()
def timing(name,rows,values,tags,scores):
    enc=Encoder("cnn").eval()
    head=RequestNet(tags,False).eval()
    frozen="joint" not in name
    load_model(enc,str(OLD/"cnn_syntax.safetensors" if frozen else P/(name+"_encoder.safetensors")))
    load_model(head,str(P/(name+".safetensors")))
    sample=random.Random(775).sample([i for i,r in enumerate(rows) if not r["cal"]],200)
    times=[];diff=[]
    for i in sample[:5]+sample:
        start=time.perf_counter_ns()
        fields=rows[i]["fields"]
        blocks=[list(parts(values[f[0]])) for f in fields]
        flat=[v for b in blocks for v in b]
        order=np.argsort(list(map(len,flat)))
        z=torch.empty((len(flat),65))
        for p in range(0,len(order),32):
            ids=order[p:p+32]
            x=torch.from_numpy(tensorize([flat[j] for j in ids])).int()
            z[ids]=enc(x)[:,:65]
        h=reduce_max(z,torch.from_numpy(np.repeat(np.arange(len(blocks)),list(map(len,blocks)))),len(fields))
        keys=torch.from_numpy(tensorize([f[1] for f in fields])).int()
        meta=torch.tensor([f[2] for f in fields])
        value=head(h[None],keys[None],meta[None],torch.ones((1,len(fields)),dtype=torch.bool)).item()
        times.append((time.perf_counter_ns()-start)/1.e6)
        diff.append(abs(float(scores[i])-value))
    assert np.isfinite(diff).all() and max(diff)<.03,(name,max(diff))
    return dict(n=len(sample),p50_ms=round(float(np.median(times[5:])),4),
                p95_ms=round(float(np.percentile(times[5:],95)),4),max_score_delta=max(diff))


def bootstrap(rows,scores):
    cal=np.array([r["cal"] for r in rows])
    a=np.array([bool(r["label"]) for r in rows])
    b=~a&~cal
    unseen=a&np.array([r["source"] in ("internet_noise","http_tarpit","indonesia_web_logs") for r in rows])
    long=a&np.array([r["long"] for r in rows])
    _,group=np.unique([r["group"] for r in rows],return_inverse=True)
    n=group.max()+1
    def calc(w):
        neg=w[g]
        index=np.argmax(neg.cumsum(1)>.005*neg.sum(1,keepdims=True),axis=1)
        t=z[np.arange(len(names)),index,None]
        hits=scores>t
        return np.column_stack([np.average(hits[:,m],weights=w[group[m]],axis=1) for m in (b,a,unseen,long)])*100
    order=np.argsort(-scores[:,cal],axis=1)
    z=np.take_along_axis(scores[:,cal],order,axis=1)
    g=group[cal][order]
    rng=np.random.default_rng(713)
    sims=np.stack([calc(np.bincount(rng.integers(n,size=n),minlength=n)) for _ in range(500)])
    out={}
    for j,k in enumerate(names[1:],1):
        ref=names.index("continue") if k.startswith("joint") else 0
        if k=="mask_continue":ref=names.index("continue")
        if k=="mask_joint":ref=names.index("mask_continue")
        out[k+" vs "+names[ref]]=dict(zip(["fpr","recall","unseen","long_recall"],
            np.percentile(sims[:,j]-sims[:,ref],[2.5,97.5],axis=0).T.round(3).tolist()))
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OLD/"local_rows.bin").open("rb") as f:allrows,values,tags=pickle.load(f)
    rows=[r for r in allrows if not r["train"]]
    s=np.stack([np.load(P/(k+".npy")) for k in names])
    assert s.shape==(len(names),21749) and np.isfinite(s).all()
    out=dict(dataset_snapshot_id="20261231_v3.4",scope="Shell only, val diagnostics",seed=SEED,
             design=json.loads((OLD/"design.json").read_text()),methods={},
             calibration="Same 7083 benign calibration requests. matched_pct interpolates retrospective equal-FPR points. Fold sensitivity excludes groups shared with attacks.",
             cpu="FP32 single-thread, 200 fixed requests, from parsed fields to verdict, no caching",
             code={f.name:sha(f) for f in P.glob("*.py")},
             inputs={f:sha(OLD/f) for f in ("pilot.py","requests_model.py","local_rows.bin","local.npz","cnn_syntax.npy","cnn_syntax.safetensors")})
    table=[]
    timing("base",rows,values,tags,s[0])
    for j,k in enumerate(names):
        m={str(q):metrics(rows,s[j],q) for q in (.005,.001)}
        m["cpu"]=timing(k,rows,values,tags,s[j])
        m["artifacts"]={p.name:sha(p) for p in (P/f"{k}.npy",P/f"{k}.safetensors",P/f"{k}_encoder.safetensors") if p.is_file()}
        print(k,m["cpu"],flush=True)
        out["methods"][k]=m
    for q in (.005,.001):
        fold=folds(rows,s,q)
        out["folds_"+str(q)]=fold
        for k in names:
            model=out["methods"][k]
            m=model[str(q)]
            row=[k,q,*[m[x]["pct"] for x in ("fpr","recall","unseen","long_miss","technical")],
                 *[m[x]["matched_pct"] for x in ("recall","unseen","long_miss")],*fold["models"][k].values(),
                 model["cpu"]["p50_ms"],model["cpu"]["p95_ms"]]
            table.append(row)
            if q==.005:print(row,flush=True)
    out["paired_95_pp_recalibrated"]=bootstrap(rows,s)
    (P/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    with (P/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","budget","fpr","recall","unseen","long_miss","technical_fpr","matched_recall",
                    "matched_unseen","matched_long_miss","oof_fpr","fold_recall","fold_unseen","fold_long_miss","cpu_p50_ms","cpu_p95_ms"])
        w.writerows(table)
