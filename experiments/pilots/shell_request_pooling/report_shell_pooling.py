"""Single-seed pilot. Benchmark model-side CPU cost including input packing, no cached representations."""
import hashlib,json,pickle,random,sys,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_model
from train_shell_field_encoder import P,Encoder,tensorize,parts,reduce_max,SEED
from train_shell_request_head import RequestNet,metrics


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def timing(name,rows,values,tags,scores,sample):
    enc,mode=name.rsplit("_",1)
    net=Encoder(enc.split("_")[0]).eval()
    load_model(net,str(P/(enc+".safetensors")))
    head=None
    if mode!="max":
        head=RequestNet(tags,mode=="attention").eval()
        load_model(head,str(P/(name+".safetensors")))
    def one(row):
        fields=row["fields"]
        blocks=[list(parts(values[f[0]])) for f in fields]
        flat=[x for g in blocks for x in g]
        order=np.argsort(list(map(len,flat)))
        z=torch.empty(len(order),65)
        for i in range(0,len(order),32):
            ids=order[i:i+32]
            x=torch.from_numpy(tensorize([flat[j] for j in ids])).int()
            z[ids]=net(x)[:,:65]
        if not head:
            return z[:,64].max().item()
        owners=torch.from_numpy(np.repeat(np.arange(len(blocks)),list(map(len,blocks))))
        h=reduce_max(z,owners,len(fields))
        keys=torch.from_numpy(tensorize([f[1] for f in fields])).int()
        meta=torch.tensor([f[2] for f in fields])
        return head(h[None],keys[None],meta[None],torch.ones((1,len(fields)),dtype=torch.bool)).item()
    us=[];diff=[]
    with torch.inference_mode():
        for i in sample[:6]:one(rows[i])
        for i in sample:
            start=time.perf_counter_ns()
            z=one(rows[i])
            us.append((time.perf_counter_ns()-start)/1000.)
            diff.append(abs(float(scores[i])-z))
    print(name,"CPU us",np.round(np.percentile(us,[50,95]),2),"max delta",max(diff),flush=True)
    assert max(diff)<.02
    return dict(requests=len(us),threads=1,p50_ms=round(float(np.median(us))/1000,4),
                p95_ms=round(float(np.percentile(us,95))/1000,4),max_score_delta=max(diff))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (P/"local_rows.bin").open("rb") as f:allrows,values,tags=pickle.load(f)
    rows=[r for r in allrows if not r["train"]]
    sample=random.Random(775).sample([i for i,r in enumerate(rows) if not r["cal"]],200)
    d=dict(dataset_snapshot_id="20261231_v3.4",design=json.loads((P/"design.json").read_text()),
           label_check_before_overlap_purge=json.loads((P/"label_check.json").read_text()),
           pilot="One seed, pure Shell vs labeled benign. Two-stage frozen local encoder, complete gateway-selected fields. Not a release exam.",
           scoring="Strict > calibration quantile. matched_pct interpolates tied scores on scored negatives (diagnostic only). long_miss counts missed requests with any marked field >512 B.",
           cpu="Single thread, 200 fixed requests; from parsed fields to score, includes window packing and neural inference, excludes HTTP parsing and gateway.",
           code={p.name:digest(p) for p in P.iterdir() if p.suffix in ('.py','.rs')},
           inputs={f:digest(P/f) for f in ('train.parquet','val.parquet','grammar','../input512/classifier_fields')},
           models={})
    for name in sys.argv[1:]:
        scores=np.load(P/(name+"_scores.npy"))
        assert scores.shape==(len(rows),) and np.isfinite(scores).all()
        m={str(q):metrics(rows,scores,q) for q in (.001,.005)}
        if name!="metadata_attention":
            m["cpu"]=timing(name,rows,values,tags,scores,sample)
        m["score_sha256"]=digest(P/(name+"_scores.npy"))
        d["models"][name]=m
        tmp=P/"report.json.tmp"
        tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
        tmp.replace(P/"report.json")
