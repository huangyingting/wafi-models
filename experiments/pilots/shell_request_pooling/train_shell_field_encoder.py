import os
import hashlib,json,random,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

P = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "shellpilot"
SEED=71


def norm(v):
    return b" ".join(v.lower().split())


def parts(v):
    for start in range(0,max(0,len(v)-512),256):
        yield v[start:start+512]
    yield v[-512:]


def tensorize(parts):
    n=max(1,max(map(len,parts)))
    x=np.zeros((len(parts),n),np.int16)
    for j,v in enumerate(parts):
        if v:
            x[j,:len(v)]=np.frombuffer(v,np.uint8).astype(np.int16)+1
        else:
            x[j,0]=257
    return x


def build():
    tr,va=[pq.read_table(P/(s+".parquet")).to_pylist() for s in ("train","val")]
    def keys(rows,marked=False):
        return {norm(f["v"]) for r in rows for f in r["items"] if not marked or f["marked"]}-{b""}
    valall=keys(va)
    valpos=keys(va,True)
    tr=[r for r in tr if not any(norm(f["v"]) in (valall if f["marked"] else valpos) for f in r["items"])]
    assert not keys(tr,True)&valall and not keys(tr)&valpos
    assert not {r["group"] for r in tr}&{r["group"] for r in va}
    assert not {r["group"] for r in va if r["cal"]}&{r["group"] for r in va if not r["cal"]}
    ids={}
    positive=set()
    benign=set()
    tags={}
    rows=[]
    for ri,r in enumerate(tr+va):
        fields=[]
        for f in r["items"]:
            v=f["v"]
            idx=ids.setdefault(v,len(ids))
            if ri<len(tr):
                if f["marked"]:positive.add(idx)
                if not r["label"] and len(v)>=4 and norm(v) not in valall:benign.add(idx)
            codes=[]
            for k,t in enumerate(f["context"]):
                if ri<len(tr) and t:tags.setdefault((k,t),len(tags)+1)
                codes.append(tags.get((k,t),0))
            fields.append((idx,f["key"],codes,f["marked"]))
        rows.append(dict(label=r["label"],fields=fields,cal=r["cal"],source=r["source"],group=r["group"],
            hard=r["hard"],long=any(f["marked"] and len(f["v"])>512 for f in r["items"]),
            novel=r["novel"],train=ri<len(tr)))
    values=list(ids)
    bylength=lambda v:min(10,len(v).bit_length())
    rng=random.Random(SEED)
    bad={norm(values[i]) for i in positive}
    bins=[[] for _ in range(11)]
    for i in sorted(benign):
        if norm(values[i]) not in bad:bins[bylength(values[i])].append(i)
    for group in bins:rng.shuffle(group)
    sampled=[]
    for i in sorted(positive):
        g=bins[bylength(values[i])]
        sampled.extend(g.pop() for _ in range(min(4,len(g))))
    train_ids=np.array(sorted(positive)+sampled)
    assert all(norm(values[i]) not in valall for i in train_ids)
    blocks=[list(parts(v)) for v in values]
    chunks=[v for b in blocks for v in b]
    counts=np.array(list(map(len,blocks)))
    data=tensorize(chunks)
    off=counts.cumsum()-counts
    ii=np.concatenate([np.arange(off[i],off[i]+counts[i]) for i in train_ids])
    pkt=b"".join(struct.pack("<I",len(chunks[j]))+chunks[j] for j in ii)+b"\xff"*4
    y=subprocess.check_output([P/"grammar"],input=pkt)
    aux=np.zeros((len(chunks),9),np.uint8)
    aux[ii]=np.frombuffer(y,np.uint8).reshape(-1,9)
    assert aux[ii,0].mean()>.95 and aux[ii,1:].sum()>0
    labels=np.zeros(len(ids),np.float32)
    labels[list(positive)]=1
    np.savez(P/"local.npz",data=data,counts=counts,aux=aux,labels=labels,train_ids=train_ids)
    import pickle
    with (P/"local_rows.bin").open("wb") as f:pickle.dump((rows,values,len(tags)),f,protocol=5)
    info=dict(train=len(tr),train_pos=sum(r["label"] for r in tr),val=len(va),val_pos=sum(r["label"] for r in va),
        cal=sum(r["cal"] for r in va),local_pos=len(positive),local_neg=len(sampled),windows=len(chunks),
        unique=len(values),seed=SEED,width=512,overlap=256,train_only_syntax_targets=len(ii))
    print(info,flush=True)
    (P/"design.json").write_text(json.dumps(info,indent=2))


class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.ln=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x,ok):
        b,n,d=x.shape
        q,k,v=self.qkv(self.ln(x)).view(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=ok[:,None,None,:])
        x=x+self.out(a.transpose(1,2).reshape_as(x))
        return x+self.ff(x)


class Encoder(nn.Module):
    def __init__(self,arch):
        super().__init__()
        self.cnn=arch=="cnn"
        self.emb=nn.Embedding(258,32,padding_idx=0)
        if self.cnn:
            self.blocks=nn.ModuleList([nn.Conv1d(32,32,5,padding=2*i,dilation=i) for i in (1,2,4)])
        else:
            self.blocks=nn.ModuleList([Attention(32),Attention(32)])
            angle=torch.arange(512)[:,None]*torch.exp(-np.log(10000.)*torch.arange(16)/16)
            self.register_buffer("pos",torch.cat([angle.sin(),angle.cos()],1),persistent=False)
        self.norm=nn.LayerNorm(32)
        self.proj=nn.Sequential(nn.Linear(64,64),nn.GELU())
        self.cls=nn.Linear(64,1)
        self.syntax=nn.Linear(64,8)

    def forward(self,x):
        ok=x.ne(0)
        z=self.emb(x)
        if self.cnn:
            for conv in self.blocks:
                z=z+F.gelu(conv((z*ok[...,None]).transpose(1,2)).transpose(1,2))
        else:
            z=z+.35*self.pos[:x.size(1)]
            for layer in self.blocks:z=layer(z,ok)
        z=self.norm(z)
        avg=(z*ok[...,None]).sum(1)/ok.sum(1,keepdim=True)
        peak=z.masked_fill(~ok[...,None],-torch.inf).amax(1)
        h=self.proj(torch.cat([avg,peak],1))
        return torch.cat([h,self.cls(h),self.syntax(h)],1)


def reduce_max(z,owner,n):
    return z.new_full((n,z.shape[1]),-torch.inf).scatter_reduce_(0,owner[:,None].expand_as(z),z,reduce="amax",include_self=False)


def fit_local(arch,syntax):
    start=time.monotonic()
    name=arch+("_syntax" if syntax else "")
    torch.manual_seed(SEED)
    net=Encoder(arch).cuda()
    a=np.load(P/"local.npz")
    matrix=a["data"]
    lengths=(matrix!=0).sum(1)
    x=torch.from_numpy(matrix).cuda().int()
    aux=torch.from_numpy(a["aux"]).cuda().float()
    y=torch.from_numpy(a["labels"]).cuda()
    ids=a["train_ids"]
    count=a["counts"];first=count.cumsum()-count
    width=np.maximum.reduceat(lengths,first)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    epochs=7
    steps=(len(ids)+127)//128
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=steps*epochs,pct_start=.14)
    print(name,"training",len(ids),"fields",steps,"steps per epoch",flush=True)
    for ep in range(epochs):
        rng=np.random.default_rng(SEED+ep)
        batches=np.array_split(rng.permutation(ids),steps)
        running=torch.zeros((),device="cuda")
        for batch in batches:
            c=count[batch]
            owner=np.repeat(np.arange(len(c)),c)
            ix=(first[batch]-c.cumsum()+c)[owner]+np.arange(len(owner))
            owner=torch.as_tensor(owner,device="cuda")
            z=net(x[ix,:int(width[batch].max())])
            pred=reduce_max(z[:,64:65],owner,len(batch)).flatten()
            loss=F.binary_cross_entropy_with_logits(pred,y[batch])
            if syntax:
                t=aux[ix]
                loss=loss+.35*(F.binary_cross_entropy_with_logits(z[:,65:],t[:,1:],reduction="none").mean(1)*t[:,0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            running+=loss.detach()
        print(name,ep+1,round(running.item()/steps,4),round(time.monotonic()-start,1),flush=True)
    net.eval()
    with torch.inference_mode():
        z=torch.empty((len(lengths),65),device="cuda")
        for idx in np.array_split(np.argsort(lengths),(len(lengths)+383)//384):
            z[idx]=net(x[idx,:int(lengths[idx].max())])[:,:65]
        out=reduce_max(z,torch.as_tensor(np.repeat(np.arange(len(count)),count),device="cuda"),len(count))
        assert torch.isfinite(out).all()
        np.save(P/(name+".npy"),out.cpu().numpy())
    save_file(net.state_dict(),str(P/(name+".safetensors")))
    print("encoded",name,round(time.monotonic()-start,1),"seconds",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    if "build" in sys.argv:build()
    torch.cuda.set_per_process_memory_fraction(.08)
    for k in sys.argv[1:]:
        if k!="build":fit_local(k.split("_")[0],k.endswith("_syntax"))
