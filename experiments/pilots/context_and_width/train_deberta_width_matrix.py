"""Train a separate DeBERTa per pool, max sequence length and seed. Max over a field's windows."""
import random
import os
import sys
from time import monotonic
import torch
import torch.nn.functional as F
import numpy as np
import pyarrow.parquet as pq
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from safetensors.torch import save_model
from tokenize_deberta_windows import BASE
from train_context_deberta import MultiTaskDebertaTeacher,_max_per_text
from build_long_window_data import TRIAL,OUT,read


def save_atomic(path,write):
    tmp=path.with_name(path.name+".partial")
    write(tmp)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp,path)


def save_array(path,values):
    def write(tmp):
        with tmp.open("wb") as f:
            np.save(f,values)
    save_atomic(path,write)


def save_progress(path,model,opt,sched,position):
    state=dict(position=position,model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
               cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
    save_atomic(path,lambda tmp:torch.save(state,tmp))


def restore_progress(path,model,opt,sched):
    state=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["position"]


class Store:
    def __init__(self,name,width):
        table=pq.read_table(TRIAL/f"{name}{width}_tokens.parquet").combine_chunks()
        tokens=table.column("ids").chunk(0)
        self.starts=tokens.offsets.to_numpy()
        self.ids=torch.as_tensor(tokens.values.to_numpy().copy(),dtype=torch.int32,device="cuda")
        self.length=np.diff(self.starts)
        owners=table.column("owner").to_numpy()
        self.count=np.bincount(owners)
        self.first=np.cumsum(self.count)-self.count
        self.width=np.maximum.reduceat(self.length,self.first)
        assert np.all(np.diff(owners)>=0) and np.min(self.count)>0 and self.length.max()<=width

    def batches(self,seed,train=True):
        rng=random.Random(seed)
        order=list(range(len(self.count)))
        rng.shuffle(order)
        order.sort(key=lambda i:(self.width[i]+31)//32)
        batches,b,n=[],[],0
        for i in order:
            size=int(self.width[i])
            limit=min(128,12288//size,3400000//(size*size))*(1 if train else 2)
            if b and n+self.count[i]>limit:
                batches.append(b)
                b,n=[],0
            b.append(i)
            n+=self.count[i]
        if b:batches.append(b)
        rng.shuffle(batches)
        return batches

    def forward(self,m,batch):
        count=self.count[batch]
        origins=np.repeat(np.arange(len(batch)),count)
        idx=np.repeat(self.first[batch]-np.cumsum(count)+count,count)+np.arange(len(origins))
        width=int(self.length[idx].max())
        pos=torch.arange(width,device="cuda")[None,:]
        ok=pos<torch.as_tensor(self.length[idx],device="cuda")[:,None]
        start=torch.as_tensor(self.starts[idx],device="cuda")[:,None]
        ids=self.ids[(start+pos).masked_fill(~ok,0)].long().masked_fill(~ok,0)
        def one(x):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                scores,lang=m(x,x.ne(0).long())
            return torch.cat([(scores[:,1]-scores[:,0])[:,None],lang],1).float()
        step=max(1,3400000//(width*width))
        if m.training and len(ids)>step:
            out=torch.cat([checkpoint(one,x,use_reentrant=False) for x in ids.split(step)])
        else:
            out=one(ids)
        return _max_per_text(out,torch.as_tensor(origins,device="cuda"),len(batch))


def init(width,seed):
    torch.manual_seed(seed)
    cfg=AutoConfig.from_pretrained(BASE,local_files_only=True)
    assert not cfg.position_biased_input and cfg.position_buckets==256
    cfg.max_position_embeddings=width
    cfg.max_relative_positions=512
    model=AutoModelForSequenceClassification.from_pretrained(BASE,config=cfg,local_files_only=True,dtype=torch.float32)
    return MultiTaskDebertaTeacher(model,cfg.hidden_size).cuda()


@torch.inference_mode()
def predict(m,val,smoke):
    m.eval()
    out=np.full(len(val.count),np.nan)
    for ids in ([[0,1,int(val.count.argmax())]] if smoke else val.batches(0,False)):
        out[ids]=val.forward(m,ids)[:,0].cpu().numpy()
        assert np.isfinite(out[ids]).all()
    assert smoke or np.isfinite(out).all()
    return out


def run(pool,width,seed,train,val,paired,labels,active,smoke):
    name=f"teacher_{pool}_{width}_{seed}"
    if not smoke and (TRIAL/f"{name}.npy").exists():
        assert (TRIAL/f"{name}.safetensors").exists() and (TRIAL/f"{name}_pairs.npy").exists()
        return
    m=init(width,seed)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.01,fused=True)
    steps=3*len(train.count)//96
    sched=get_cosine_schedule_with_warmup(opt,int(.06*steps),steps)
    y,lang=labels
    t=monotonic()
    progress=TRIAL/(name+".resume.pt")
    first,skip,prior,prior_loss=0,0,0,0.
    if not smoke and progress.is_file():
        first,skip,prior,prior_loss=restore_progress(progress,m,opt,sched)
        print("restored",name,first+1,skip,flush=True)
    for e in range(first,1 if smoke else 3):
        batches=train.batches(seed*100+e)
        if smoke:batches=[max(batches,key=len),[int(train.count.argmax())],batches[0]]
        m.train()
        opt.zero_grad(set_to_none=True)
        seen,loss=(prior,prior_loss) if e==first else (0,0.)
        acc=0
        last_save=skip if e==first else 0
        for j,b in enumerate(batches,1):
            if e==first and j<=skip:
                continue
            z=train.forward(m,b)
            ce=F.binary_cross_entropy_with_logits(z[:,0],y[b],reduction="none")
            l=((1.-torch.exp(-ce)).clamp_min(1e-6).pow(1.5)*ce).mean()+.3*F.binary_cross_entropy_with_logits(z[:,1:],lang[b])
            (l*len(b)).backward()
            acc+=len(b)
            if acc>=96 or j==len(batches):
                torch._foreach_div_([p.grad for p in m.parameters() if p.grad is not None],float(acc))
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc=0
            loss+=l.detach().item()*len(b)
            seen+=len(b)
            if not smoke and acc==0 and (j-last_save>=500 or j==len(batches)):
                pos=(e+1,0,0,0.) if j==len(batches) else (e,j,seen,loss)
                save_progress(progress,m,opt,sched,pos)
                last_save=j
            if j in (1,50,len(batches)) or j%500==0:
                print(name,e+1,j,len(batches),seen,round(loss/seen,5),round(monotonic()-t,1),
                      "s peak GB",round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
        assert smoke or seen==len(y)
    s=predict(m,val,smoke)
    paired_scores=predict(m,paired,smoke)
    if not smoke:
        save_atomic(TRIAL/f"{name}.safetensors",lambda p:save_model(m,str(p)))
        save_array(TRIAL/f"{name}_pairs.npy",paired_scores)
        save_array(TRIAL/f"{name}.npy",np.where(active,s,-np.inf))
        progress.unlink(missing_ok=True)
    print("done",name,round(monotonic()-t,1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.155)
    width=int(sys.argv[1])
    assert width in (512,1024)
    smoke="--smoke" in sys.argv
    val=Store("score",width)
    pairs=Store("pairs",width)
    active=np.array([x["active"] for x in read("score")])
    sets={}
    for k in ("natural","expanded"):
        data=Store(k,width)
        meta=pq.read_table(OUT/(k+".parquet"),columns=["label","mask"])
        assert len(data.count)==meta.num_rows
        y=torch.tensor(meta.column("label").to_pylist(),dtype=torch.float32,device="cuda")
        bits=torch.tensor(meta.column("mask").to_pylist(),device="cuda")
        sets[k]=(data,(y,((bits[:,None]>>torch.arange(13,device="cuda"))&1).float()))
    for seed in ([1] if smoke else [1,2,3]):
        for k,(data,labels) in sets.items():
            run(k,width,seed,data,val,pairs,labels,active,smoke)
