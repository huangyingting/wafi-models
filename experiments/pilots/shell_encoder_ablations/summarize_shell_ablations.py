"""Matched Shell ablation. Scores and hashes only, never request text, keys or group IDs."""
import csv
from train_shell_readout_heads import *

models=[*REF,*STUDENTS,*OTHERS,"shift","sqrt","frozen_t"]
groups_new=("internet_noise","http_tarpit","indonesia_web_logs")


def masks(rows,vals):
    a=np.array([bool(r["label"]) for r in rows])
    cal=np.array([r["cal"] for r in rows])
    lengths=np.array([max([len(vals[i]) for i,k,c,m in r["fields"] if m] or [0]) for r in rows])
    return dict(a=a,cal=cal,b=~cal&~a,
        new=a&np.array([r["source"] in groups_new for r in rows]),
        short=a&(lengths<=128),mid=a&(lengths>128)&(lengths<=512),long=a&(lengths>512),
        novel=a&np.array([r["novel"] for r in rows]))


def pairs(scores,rows,m,budget):
    # Recompute matched-FPR thresholds in every cluster resample, including fractional ties.
    _,gi=np.unique([r["group"] for r in rows],return_inverse=True)
    num=int(gi.max()+1)
    pos=scores[:,m["a"]]
    neg=scores[:,m["b"]]
    order=np.argsort(-neg,axis=1)
    neg=np.take_along_axis(neg,order,axis=1)
    owner=gi[m["b"]][order]
    sub=np.array([m[k][m["a"]] for k in ("a","new","mid","long")])
    def fit(weights):
        w=weights[owner]
        target=w.sum(1)*budget
        rank=np.argmax(np.cumsum(w,axis=1,dtype=np.int32)>target[:,None],axis=1)
        t=neg[np.arange(len(rank)),rank,None]
        part=(target-(w*(neg>t)).sum(1))/(w*(neg==t)).sum(1)
        assert ((part>=0)&(part<=1)).all()
        p=(pos>t)+part[:,None]*(pos==t)
        wp=sub*weights[gi[m["a"]]]
        return (100*p@wp.T)/wp.sum(1)
    base=fit(np.ones(num,np.int32))
    sims=[]
    rng=np.random.default_rng(971)
    for _ in range(500):
        sims.append(fit(np.bincount(rng.integers(num,size=num),minlength=num).astype(np.int32)))
    return base,np.asarray(sims)


def compare(model_list,rows,vals):
    m=masks(rows,vals)
    ids=np.array([f[0] for r in rows for f in r["fields"]])
    target=np.array([f[3] for r in rows for f in r["fields"]])
    counts=np.array([len(r["fields"]) for r in rows])
    first=counts.cumsum()-counts
    results={}
    table=[]
    score_map={}
    for name in model_list:
        z=np.load(get_features(name),mmap_mode="r")[ids,64]
        local=np.maximum.reduceat(z,first)
        truth=np.maximum.reduceat(np.where(target,z,-np.inf),first)
        cp=ROOT/f"{name}_cpu.json"
        cpu=json.loads(cp.read_text()) if cp.exists() else {}
        rec=results[name]={"cpu":cpu}
        log=ROOT/f"{name}_local.json"
        if log.exists():rec["training"]=json.loads(log.read_text())
        for stage in ("max","pool"):
            path=ROOT/f"{name}_{stage}.npy"
            if not path.exists():continue
            assert np.isfinite(np.load(path)).all()
            if stage=="max":assert np.allclose(local,np.load(path))
            else:assert sha(path)==(ROOT/f"{name}.done").read_text().strip()
            s=np.load(path)
            score_map[name,stage]=s
            rec[stage]={"sha256":sha(path)}
            for q in (.005,.001):
                measure=metrics(rows,s,q)
                cut=measure["cutoff"]
                ref=s[m["b"]]
                t=np.sort(ref)[::-1][int(q*len(ref))]
                share=(q*len(ref)-(ref>t).sum())/(ref==t).sum()
                hit=(s>t)+share*(s==t)
                assert np.isclose(hit[m["b"]].mean(),q)
                for k in ("short","mid","long"):
                    measure[k+"_recall"]=dict(n=int(m[k].sum()),pct=round(float((s[m[k]]>cut).mean()*100),4),
                                               matched_pct=round(float(hit[m[k]].mean()*100),4))
                if stage=="max":
                    measure["direct_target_matched_pct"]=round(float(100*((truth>t)+share*(truth==t))[m["a"]].mean()),4)
                rec[stage][str(q)]=measure
                table.append([name,stage,q,*[measure[k]["pct"] for k in ("fpr","recall","unseen","long_miss")],
                              *[measure[k]["matched_pct"] for k in ("recall","unseen","novel","short_recall","mid_recall","long_miss")],
                              *cpu.get(stage,[None,None])])
    return results,table,score_map,m


def intervals(rows,m,scores,models,stage):
    selected=np.stack([scores[k,stage] for k in models])
    base,sims=pairs(selected,rows,m,.005)
    out={}
    for i,name in enumerate(models):
        cmp="student" if name in STUDENTS or name in ("cnn","transformer","cnn_syntax") else "transformer"
        if name==cmp:continue
        j=models.index(cmp)
        ci=np.percentile(sims[:,i]-sims[:,j],[2.5,97.5],axis=0)
        out[name+" minus "+cmp]={k:dict(pp=round(float(base[i,z]-base[j,z]),3),ci95=ci[:,z].round(3).tolist())
                                for z,k in enumerate(("recall","unseen","mid_recall","long_recall"))}
    for left,right in (("ngram_t","frozen_t"),("shift","student"),("shift","cnn_syntax"),
                       ("shift","wide"),("shift","longer"),("student_syntax","cnn_syntax")):
        i,j=models.index(left),models.index(right)
        ci=np.percentile(sims[:,i]-sims[:,j],[2.5,97.5],axis=0)
        out[left+" minus "+right]={k:dict(pp=round(float(base[i,z]-base[j,z]),3),ci95=ci[:,z].round(3).tolist())
                                  for z,k in enumerate(("recall","unseen","mid_recall","long_recall"))}
    return out


if __name__=="__main__":
    rows,vals,tags=requests()
    va=[r for r in rows if not r["train"]]
    fast="--partial" in sys.argv
    labels=[name for name in models if (ROOT/f"{name}.done").is_file()] if fast else models
    results,table,scores,m=compare(labels,va,vals)
    file="snapshot" if fast else "comparison"
    for row in table:
        if row[2]==.005 and row[1]=="pool":print(row,flush=True)
    with (ROOT/(file+".csv")).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["encoder","head","budget","fpr","recall","unseen","long_miss","matched_recall",
           "matched_unseen","matched_novel","matched_short","matched_mid","matched_long_miss","cpu_p50_ms","cpu_p95_ms"])
        w.writerows(table)
    if fast:sys.exit(0)
    assert len(scores)==2*len(models) and all(rec["cpu"] for rec in results.values())
    doc=dict(dataset_snapshot_id="20261231_v3.4",seed=SEED,split="Shell-only vs benign (val only)",
        n={k:int(v.sum()) for k,v in m.items()},inputs={f:sha(SRC/f) for f in ("local_rows.bin","local.npz","pilot.py","requests_model.py")},
        code={p.name:sha(p) for p in ROOT.glob("*.py")},artifacts={p.name:sha(p) for p in ROOT.glob("*.safetensors")},
        policy="Max and learned pool over the same fields and windows. Fixed train batches. Student 96d and other 64d local representations enter the same 48d head with adjusted input width. Matched metrics interpolate ties retrospectively; observed metrics use benign calibration only.",
        cpu="PyTorch FP32 one thread, same 100 requests from parsed values to score. P50 and P95 milliseconds; not live latency.",
        results=results,paired={k:intervals(va,m,scores,labels,k) for k in ("max","pool")})
    (ROOT/"report.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
