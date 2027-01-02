"""Matched Shell-only field training. Never read validation labels during optimization."""
import os
from pathlib import Path
import sys,pickle,time,json,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_model

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
ROOT = WORK / "shellablate"
SRC = WORK / "shellpilot"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shell_request_pooling"))
from train_shell_field_encoder import SEED,Encoder,Attention,reduce_max,parts,tensorize
from train_shell_request_head import Requests,RequestNet,metrics


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def requests():
    with (SRC/"local_rows.bin").open("rb") as f:rows,vals,tags=pickle.load(f)
    tr=[r for r in rows if r['train']]
    va=[r for r in rows if not r['train']]
    assert not {r["group"] for r in tr}&{r["group"] for r in va}
    assert not {r["group"] for r in va if r["cal"]}&{r["group"] for r in va if not r["cal"]}
    assert (len(tr),sum(r["label"] for r in tr),len(va))==(14490,2490,21749)
    return rows,vals,tags


def lower(x):
    return torch.where((x>=66)&(x<=91),x+32,x)


def grams(x,n=5):
    """Ordered 16-bit FNV-1a, bucket + 1, zero pad. Input bytes use 1..256."""
    m=x.size(1)
    a=F.pad(x.int(),(0,n-1))
    h=torch.full_like(x,2166136261 & 65535,dtype=torch.int32)
    out=[]
    for i in range(n):
        y=a[:,i:i+m]
        h=((h^(y-1))*403)&65535
        if i or n==1:out.append(torch.where((y>0)&(y<=256),h+1,0))
    return torch.stack(out,2)


class Fields:
    def __init__(self):
        with np.load(SRC/"local.npz") as t:
            self.counts=t["counts"]
            self.ids=t["train_ids"]
            self.labels=torch.from_numpy(t["labels"]).cuda()
            x=t["data"]
            self.aux=torch.from_numpy(t["aux"]).cuda().float()
        assert len(self.ids)==12745 and self.labels[self.ids].sum()==2549
        self.first=self.counts.cumsum()-self.counts
        self.x=torch.from_numpy(x).cuda().int()
        self.lengths=np.count_nonzero(x,1)
        self.width=np.maximum.reduceat(self.lengths,self.first)
        self.order=np.argsort(self.lengths)
        self.owner=torch.as_tensor(np.repeat(np.arange(len(self.counts)),self.counts),device="cuda")

    @torch.inference_mode()
    def encode(self,model):
        model.eval()
        out=None
        for idx in np.array_split(self.order,(len(self.order)+383)//384):
            h,logit,_=model(self.x[idx,:self.lengths[idx[-1]]])
            v=torch.cat((h[:,:64],logit,h[:,64:]),1)
            if out is None:out=torch.empty((len(self.lengths),v.shape[1]),device="cuda")
            out[idx]=v
        final=reduce_max(out,self.owner,len(self.counts))
        assert torch.isfinite(final).all()
        return final.cpu().numpy()

    def fit(self,model,name,epochs=7,syntax=False,lr=.002):
        start=time.monotonic()
        model=model.cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=lr,fused=True)
        steps=(len(self.ids)+127)//128
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps*epochs,pct_start=.14)
        losslog=[]
        print(name,"params",sum(p.numel() for p in model.parameters()),flush=True)
        for ep in range(epochs):
            model.train()
            total=torch.zeros((),device="cuda")
            for batch in np.array_split(np.random.default_rng(SEED+ep).permutation(self.ids),steps):
                c=self.counts[batch]
                owner=np.repeat(np.arange(len(c)),c)
                ix=(self.first[batch]-c.cumsum()+c)[owner]+np.arange(len(owner))
                owner=torch.as_tensor(owner,device="cuda")
                _,z,aux=model(self.x[ix,:self.width[batch].max()])
                logits=reduce_max(z,owner,len(batch)).flatten()
                loss=F.binary_cross_entropy_with_logits(logits,self.labels[batch])
                if syntax:
                    t=self.aux[ix]
                    loss=loss+.35*(F.binary_cross_entropy_with_logits(aux,t[:,1:],reduction="none").mean(1)*t[:,0]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                total+=loss.detach()
            losslog.append(round(total.item()/steps,6))
            if ep in (0,epochs-1) or ep%5==4:print(name,ep+1,losslog[-1],round(time.monotonic()-start,1),flush=True)
        out=self.encode(model)
        save_file(model.state_dict(),str(ROOT/f"{name}.safetensors"))
        np.save(ROOT/f"{name}_features.npy",out)
        info=dict(name=name,seed=SEED,epochs=epochs,steps=steps*epochs,lr=lr,syntax=syntax,loss=losslog,
                  params=sum(p.numel() for p in model.parameters()),duration_s=round(time.monotonic()-start,2))
        (ROOT/f"{name}_local.json").write_text(json.dumps(info,indent=2))
        print("saved",name,info["duration_s"],flush=True)
