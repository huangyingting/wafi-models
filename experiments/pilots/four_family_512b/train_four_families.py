"""Resumable, validation-only, paired 512-byte training trial."""
import json
import os
import sys
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_model
from wafi_models.waf_attack.student_ngram_mlp import _max_per_text
from build_512b_windows import OUT, sha
from models_four_families import make

EPOCHS = 3
BATCH = 512


def atomic(path, fn):
    tmp = path.with_suffix(path.suffix+".pending")
    with tmp.open("wb") as f:
        fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


class Store:
    def __init__(self, arch, key, split, mode, smoke):
        self.arch = arch
        self.mode = mode
        with np.load(OUT/f"{key}_{split}.npz") as a:
            self.counts = a["counts"]
            self.lengths = a["lengths"]
            self.active = a["active"]
            self.flat = torch.from_numpy(a["data"]).cuda()
            self.codes = torch.from_numpy(a["codes"]).cuda()
            self.prefix = torch.from_numpy(a["prefix"]).cuda()
            self.raw = a["raw"]
            self.y = torch.as_tensor(a["labels"],dtype=torch.float32,device="cuda")
            mask = torch.from_numpy(a["masks"]).cuda()
            self.lang = ((mask[:,None]>>torch.arange(13,device="cuda"))&1).float()
        self.first = self.counts.cumsum()-self.counts
        self.starts = self.lengths.cumsum()-self.lengths
        assert self.lengths.sum()==len(self.flat) and self.counts.sum()==len(self.lengths)
        self.widths = np.maximum.reduceat(self.lengths,self.first)
        self.indices = np.arange(len(self.counts))
        if smoke:
            self.indices = np.unique(np.r_[self.indices[:1536],self.counts.argmax(),self.widths.argmax()])

    def batches(self, seed):
        ids = self.indices.copy()
        if seed:
            np.random.default_rng(seed).shuffle(ids)
        return np.array_split(ids, (len(ids)+BATCH-1)//BATCH)

    def parts(self, ids):
        if self.arch=="student":
            yield ids
            return
        ordered = ids[np.argsort(self.widths[ids])]
        start = used = 0
        for j,i in enumerate(ordered):
            n = self.widths[i]
            limit = min(192,14000//n,2200000//(n*n)) if self.arch=="teacher" else min(640,512000//n)
            if used and used+self.counts[i]>limit:
                yield ordered[start:j]
                start,used = j,0
            used += self.counts[i]
        yield ordered[start:]

    def forward(self, model, ids):
        count = self.counts[ids]
        owners = np.repeat(np.arange(len(ids)),count)
        idx = np.arange(len(owners)) + (self.first[ids]-count.cumsum()+count)[owners]
        if self.mode=="raw":
            keep = self.raw[idx]
            idx,owners = idx[keep],owners[keep]
        lens = self.lengths[idx]
        size = int(lens.max())
        starts = torch.as_tensor(self.starts[idx],device="cuda")
        lengths = torch.as_tensor(lens,device="cuda")
        ctx = self.codes[idx]
        if self.mode=="raw":
            ctx.zero_()
        elif self.mode=="decode":
            ctx[:,1:] = 0
        elif self.mode=="type":
            ctx[:,3:] = 0
        if self.arch=="student":
            pos = F.pad(lengths.cumsum(0),(1,0))
            n = int(lens.sum())
            indices = torch.arange(n,device="cuda")+torch.repeat_interleave(starts-pos[:-1],lengths,output_size=n)
            logits = model(self.flat[indices],pos,ctx)
        else:
            positions = torch.arange(size,device="cuda")[None,:]
            mask = positions>=lengths[:,None]
            inputs = self.flat[(starts[:,None]+positions).masked_fill(mask,0)].masked_fill(mask,0)
            def one(x,l,c):
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=model.training or self.arch=="teacher"):
                    return model(x,l,c).float()
            step = max(1,2200000//(size*size)) if self.arch=="teacher" else 512
            if len(idx)>step:
                logits = torch.cat([checkpoint(one,x,l,c,use_reentrant=False) if model.training else one(x,l,c)
                                    for x,l,c in zip(inputs.split(step),lengths.split(step),ctx.split(step),strict=True)])
            else:
                logits = one(inputs,lengths,ctx)
        owners = torch.as_tensor(owners,device="cuda")
        pooled = _max_per_text(logits,owners,len(ids))
        if model.training:
            return pooled
        head = _max_per_text(logits[:,0:1].masked_fill(~self.prefix[idx,None],-torch.inf),owners,len(ids))
        return torch.cat((pooled[:,:1],head),1)

    @torch.inference_mode()
    def score(self, model):
        model.eval()
        out = np.full((len(self.y),2),np.nan,np.float32)
        for batch in self.batches(0):
            for ids in self.parts(batch):
                out[ids] = self.forward(model,ids).cpu().numpy()
        s = out[self.indices]
        assert np.isfinite(s).all() and (s[:,0]>=s[:,1]).all()
        out[~self.active] = -np.inf
        return out


def run(arch, mode, seed, tr, va, lock, smoke):
    name = f"{arch}_{mode}_{seed}"
    result = OUT/(name+".json")
    if result.exists() and not smoke:
        prior = json.loads(result.read_text())
        assert prior["recipe"]==lock
        for p,h in prior["artifacts"].items():
            assert sha(OUT/p)==h
        return
    torch.manual_seed(seed)
    net = make(arch).cuda()
    lr = {"student":.004,"cnn":.0015,"transformer":.0015,"teacher":4e-5}[arch]
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001 if arch=="student" else .01,fused=True)
    steps = len(tr.batches(1))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=EPOCHS*steps,pct_start=.1)
    progress = OUT/(name+".resume.pt")
    first = 0
    if not smoke and progress.exists():
        st = torch.load(progress,map_location="cpu",weights_only=True)
        assert st["recipe"]==lock
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["schedule"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        first = st["steps"]
        print("resume",name,first,flush=True)
        del st
    t = monotonic()
    losses = []
    for epoch in range(first//steps,1 if smoke else EPOCHS):
        net.train()
        for i,batch in enumerate(tr.batches(seed*100+epoch)):
            step = epoch*steps+i+1
            if step<=first:
                continue
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((),device="cuda")
            for ids in tr.parts(batch):
                z = tr.forward(net,ids)
                bce = F.binary_cross_entropy_with_logits(z[:,0],tr.y[ids],reduction="none")
                loss = ((1.-torch.exp(-bce))*bce).mean()+.3*F.binary_cross_entropy_with_logits(z[:,1:],tr.lang[ids])
                loss = loss*(len(ids)/len(batch))
                loss.backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(total)
            if i==0 or (i+1)%100==0 or i+1==steps:
                print(name,epoch+1,i+1,steps,"loss",round(torch.stack(losses).mean().item(),5),
                      "seconds",round(monotonic()-t,1),"GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
                losses.clear()
            if not smoke and (i+1==steps or (arch=="teacher" and (i+1)%100==0)):
                state = dict(recipe=lock,steps=step,net=net.state_dict(),optimizer=opt.state_dict(),
                             schedule=sched.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
                atomic(progress, lambda f:torch.save(state,f))
    scores = va.score(net)
    if not smoke:
        weights = OUT/(name+".safetensors")
        save_model(net,str(weights)+".pending")
        os.replace(str(weights)+".pending",weights)
        path = OUT/(name+".npy")
        atomic(path,lambda f:np.save(f,scores))
        doc = dict(recipe=lock,name=name,params=sum(p.numel() for p in net.parameters()),epochs=EPOCHS,
                   fields=len(tr.indices),steps=EPOCHS*steps,artifacts={f.name:sha(f) for f in (weights,path)})
        atomic(result,lambda f:f.write(json.dumps(doc,indent=2).encode()))
        progress.unlink(missing_ok=True)
    print("smoke" if smoke else "done",name,round(monotonic()-t,1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12 if sys.argv[1]=="teacher" else .06)
    arch,mode = sys.argv[1:3]
    assert mode in ("raw","decode","type","local")
    smoke = "--smoke" in sys.argv
    key = "sequence" if arch in ("cnn","transformer") else arch
    lock = json.loads((OUT/f"{key}_cache.json").read_text())
    for file,digest in lock.items():
        assert sha(OUT/file)==digest,file
    lock["run.py"] = sha(OUT/"run.py")
    tr,va = (Store(arch,key,k,mode,smoke) for k in ("fit","score"))
    for seed in ([1] if smoke else map(int,sys.argv[3:])):
        run(arch,mode,seed,tr,va,lock,smoke)
