"""Score a complete matched panel and time the same preprocessed fields on one CPU thread."""
from collections import defaultdict
import json
import random
import sys
import time
import numpy as np
import torch
from safetensors.torch import load_model
from gram_sequence_models import DIR, MODELS, WIDTHS, model_for, spec_for, windows_for
from train_gram_sequence_models import atomic
from build_context_width_splits import W, read
from build_fullpool_ablation import sha
from eval_diagnostics import causes
from eval_group_calibration import evaluate, masks, partial, rate
from eval_robustness import transitions
import report_byte_models as report
from bench_byte_models_cpu import padded


def save(path,doc):
    atomic(path,lambda f:f.write((json.dumps(doc,indent=1,allow_nan=False)+"\n").encode()))


def validate(name,seeds):
    for seed in seeds:
        p=DIR/f"{name}_{seed}.json"
        meta=json.loads(p.read_text())
        assert meta["name"]==p.stem and meta["epochs"]==12
        assert len(meta["artifacts"])==3
        for file,h in meta["artifacts"].items():
            assert sha(DIR/file)==h,file


@torch.inference_mode()
def timing(model_name,width,items,field_logits):
    name=f"{model_name}_{width}"
    model=model_for(model_name).eval()
    load_model(model,str(DIR/f"{name}_1.safetensors"),strict=True)
    data=[]
    spec=spec_for(width)
    error=[]
    for band,i,row in items:
        inputs=padded([[b+1 for b in view] for view in windows_for(row,spec)])
        actual=model(*inputs)[:,0].max().item()
        error.append(abs(float(field_logits[i])-actual))
        data.append((band,inputs))
    assert np.isfinite(error).all()
    us=defaultdict(list)
    for _ in range(3):
        for band,inputs in data:
            start=time.perf_counter_ns()
            model(*inputs)[:,0].max()
            us[band].append((time.perf_counter_ns()-start)/1000)
    return dict(params=sum(p.numel() for p in model.parameters()),
                cpu_us_p50_p90={k:np.percentile(x,[50,90]).round(1).tolist() for k,x in us.items()},
                max_abs_logit_diff=round(max(error),6))


def items_for_cpu(fields):
    rng=random.Random(775)
    chosen=[]
    for a,b in ((4,128),(129,512),(513,1024),(1025,2048)):
        ids=[i for i,r in enumerate(fields) if r["active"] and a<=r["length"]<=b]
        chosen.extend((f"{a}-{b}",i,fields[i]) for i in rng.sample(ids,128))
    rng.shuffle(chosen)
    return chosen


def get(name,seeds,fields):
    root,prefix=DIR,name
    if name.startswith("ngram_"):
        width=int(name.split("_")[1])
        root=W/("window1024" if width==1024 else "fullpool")
        prefix="natural"
        pairs=[W/"width"/f"student_natural_{width}_{s}_pairs.npy" for s in seeds]
    else:
        validate(name,seeds)
        pairs=[root/f"{prefix}_{s}_pairs.npy" for s in seeds]
    scores=np.stack([np.load(root/f"{prefix}_{s}.npy") for s in seeds])
    paired=np.stack([np.load(p) for p in pairs])
    assert paired.shape==(len(seeds),7126) and np.isfinite(paired).all()
    assert np.array_equal(np.isfinite(scores),np.tile([x["active"] for x in fields],(len(seeds),1)))
    return scores,paired


def run(seeds,widths,models,measure_cpu):
    rows=read("requests")
    fields=read("score")
    m=masks(rows)
    groups=items_for_cpu(fields)
    assert m["attacks"].sum()==21066 and m["benign"].sum()==13251 and m["new_source"].sum()==970
    lengths=np.array([x["length"] for x in rows])
    test_sources=sorted({x["source"] for i,x in enumerate(rows) if m["new_source"][i]})
    extra={"513-1024":(lengths>512)&(lengths<=1024),">1024":lengths>1024,
           **{s:np.array([x["source"]==s for x in rows]) for s in test_sources}}
    results,arrays={},{}
    names=["ngram_512","ngram_1024"]+[f"{k}_{w}" for w in widths for k in models]
    for name in names:
        scores,paired=get(name,seeds,fields)
        d,z,t=evaluate(rows,m,scores)
        arrays[name]=z,t
        entry={"metrics":d,"details":{},"fp":causes(rows,fields,m,scores)}
        for q,metrics in d.items():
            threshold=np.array(metrics["cutoff_logits"])[:,None]
            hit=z>threshold
            alarms=rate(hit,m["benign"])
            assert alarms==metrics["benign"]
            entry["details"][q]=dict(
                paired=transitions(paired[:,::2]>threshold,paired[:,1::2]>threshold,np.ones(3563,bool)),
                slices={k:rate(hit,take&m["attacks"]) for k,take in extra.items()})
        if measure_cpu and not name.startswith("ngram_"):
            arch,n=name.rsplit("_",1)
            path=DIR/f"cpu_{name}.json"
            if not path.exists():
                save(path,timing(arch,int(n),groups,scores[0]))
            entry["timing"]=json.loads(path.read_text())
        results[name]=entry
        v=d["0.005"]
        print(name,"recall/FP/new/long/paired loss",*(v[k]["pct"] for k in ("attacks","benign","new_source","very_long_attack")),
              entry["details"]["0.005"]["paired"]["loss_among_hits_pct"],flush=True)
    curves={str(q):partial(arrays,m,q) for q in (.001,.005)}
    doc=dict(recipe=json.loads((DIR/"recipe.json").read_text()),seeds=seeds,conditions=results,curves=curves,
             cpu="FP32, one thread, no preprocessing, 128 fields per band, median and p90 over 3 repetitions, microseconds")
    if len(seeds)==3:
        report.MODELS=names
        doc["intervals"]=report.intervals(rows,arrays,m)
    return doc


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seeds=list(range(1,int(sys.argv[1])+1))
    assert len(seeds) in (1,2,3)
    result=run(seeds,WIDTHS,MODELS,True)
    save(DIR/f"comparison_{len(seeds)}seeds.json",result)
