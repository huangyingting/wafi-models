"""Train old and redesigned sequence models on identical uncapped fields and windows."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import random
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from gram_sequence_models import DIR,MODELS,WIDTHS,model_for,spec_for,windows_for
from build_context_width_splits import W
from train_byte_sequence_models import Fields
from build_fullpool_ablation import sha


def atomic(path,fn):
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("wb") as stream:
        fn(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,path)


class Packed(Fields):
    def __init__(self,rows,width):
        self.rows=rows
        spec=spec_for(width)
        self.groups=[]
        chunks=[]
        for row in rows:
            start=len(chunks)
            chunks.extend(windows_for(row,spec))
            self.groups.append((start,len(chunks)-start,max(map(len,chunks[start:]))))
        maxlen=max(map(len,chunks))
        assert maxlen<=2048
        ids=np.zeros((len(chunks),maxlen),np.int32)
        for i,w in enumerate(chunks):
            ids[i,:len(w)]=np.frombuffer(w,np.uint8).astype(np.int32)+1
        self.ids=torch.from_numpy(ids).cuda()
        self.lengths=torch.tensor(list(map(len,chunks)),device="cuda")
        print("data",width,len(rows),len(chunks),maxlen,flush=True)


def score(net,data):
    net.eval()
    out=np.full(len(data.rows),np.nan,np.float32)
    with torch.inference_mode():
        for batch in data.batches(0):
            out[batch]=data.predict(net,batch)[:,0].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def train(arch,width,seed,data,val,pairs,smoke):
    name=f"{arch}_{width}_{seed}"
    done=DIR/f"{name}.json"
    if done.exists() and not smoke:
        for file,h in json.loads(done.read_text())["artifacts"].items():
            assert sha(DIR/file)==h
        return
    start=time.monotonic()
    torch.manual_seed(seed)
    net=model_for(arch).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,fused=True)
    epochs=1 if smoke else 12
    plan=[data.batches(seed*100+i) for i in range(epochs)]
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0015,total_steps=sum(map(len,plan)),pct_start=.1)
    y=torch.tensor([x["label"] for x in data.rows],device="cuda",dtype=torch.float32)
    bits=torch.tensor([x["mask"] for x in data.rows],device="cuda")
    langs=((bits[:,None]>>torch.arange(13,device="cuda"))&1).float()
    progress=DIR/(name+".resume.pt")
    first=0
    if progress.exists() and not smoke:
        ckpt=torch.load(progress,map_location="cpu",weights_only=True)
        assert ckpt["name"]==name and ckpt["fingerprint"]==sha(DIR/"recipe.json")
        net.load_state_dict(ckpt["net"])
        optim.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["lr"])
        torch.set_rng_state(ckpt["cpu"])
        torch.cuda.set_rng_state(ckpt["gpu"])
        first=ckpt["epoch"]
        print("resumed",name,first,flush=True)
        del ckpt
    for e in range(first,epochs):
        net.train()
        seen=0
        total=torch.zeros((),device="cuda")
        for batch in plan[e]:
            pred=data.predict(net,batch)
            ce=F.binary_cross_entropy_with_logits(pred[:,0],y[batch],reduction="none")
            loss=((1-torch.exp(-ce))*ce).mean()+.3*F.binary_cross_entropy_with_logits(pred[:,1:],langs[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optim.step()
            sched.step()
            total+=loss.detach()*len(batch)
            seen+=len(batch)
        assert seen==len(y)
        print(name,e+1,round(total.item()/seen,5),round(time.monotonic()-start,1),
              "s peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        if not smoke:
            ckpt=dict(net=net.state_dict(),opt=optim.state_dict(),lr=sched.state_dict(),epoch=e+1,
                      cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),name=name,fingerprint=sha(DIR/"recipe.json"))
            atomic(progress,lambda f:torch.save(ckpt,f))
            del ckpt
    scores=score(net,val)
    active=np.array([x["active"] for x in val.rows],dtype=bool)
    scores[~active]=-np.inf
    pair_scores=score(net,pairs)
    if not smoke:
        path=DIR/(name+".safetensors")
        save_file(net.state_dict(),str(path)+".partial")
        os.replace(str(path)+".partial",path)
        atomic(DIR/(name+".npy"),lambda f:np.save(f,scores))
        atomic(DIR/(name+"_pairs.npy"),lambda f:np.save(f,pair_scores))
        doc=dict(name=name,epochs=epochs,params=sum(p.numel() for p in net.parameters()),
                 artifacts={name+ext:sha(DIR/(name+ext)) for ext in (".safetensors",".npy","_pairs.npy")})
        atomic(done,lambda f:f.write(json.dumps(doc,indent=2).encode()))
        progress.unlink(missing_ok=True)
    print("done",name,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.08)
    smoke="--smoke" in sys.argv
    meta=json.loads((W/"width/students.json").read_text())
    for file in ("fullpool/natural.parquet","score.parquet","requests.parquet","width/pairs.parquet"):
        assert sha(W/file)==meta["inputs"][file]
    trainrows=pq.read_table(W/"fullpool/natural.parquet",columns=["views","context","label","mask"]).to_pylist()
    valrows=pq.read_table(W/"score.parquet",columns=["views","context","active"]).to_pylist()
    pairs=pq.read_table(W/"width/pairs.parquet",columns=["views","context"]).to_pylist()
    if smoke:
        trainrows=sorted(trainrows,key=lambda x:sum(len(v) for v in x["views"]),reverse=True)[:4]+trainrows[:1536]
        valrows=valrows[:250]
        pairs=pairs[:126]
    else:
        recipe=dict(input_sha256=meta["inputs"],train="fullpool/natural.parquet",architecture=sha(DIR/"net2.py"),
                    reference=sha(W/"arch/net.py"),reference_batch=sha(W/"arch/train_arch.py"),
                    widths=WIDTHS,models=MODELS,seeds=[1,2,3],overlap=.5,epochs=12,lr=.0015,optimizer="AdamW")
        path=DIR/"recipe.json"
        text=json.dumps(recipe,indent=2)
        if path.exists():assert path.read_text()==text
        else:path.write_text(text)
    for seed in ([1] if smoke else [1,2,3]):
        for width in WIDTHS:
            if not smoke and all((DIR/f"{a}_{width}_{seed}.json").exists() for a in MODELS):continue
            tr,va,pa=[Packed(rows,width) for rows in (trainrows,valrows,pairs)]
            for arch in MODELS:
                train(arch,width,seed,tr,va,pa,smoke)
            del tr,va,pa
            torch.cuda.empty_cache()
