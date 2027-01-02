"""From-scratch architecture trial on the frozen pilot, without modifying the original runs."""
import sys
import time
import random
import json
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from byte_sequence_models import ByteModel, windows, HERE
from build_context_width_splits import read
from wafi_models.waf_attack.student_ngram_mlp import _max_per_text


class Fields:
    def __init__(self, rows):
        self.rows=rows
        flat=[]
        self.groups=[]
        for i,r in enumerate(rows):
            start=len(flat)
            flat.extend(windows(r))
            self.groups.append((start,len(flat)-start,max(map(len,flat[start:]))))
        width=max(map(len,flat))
        assert (width+3)//4<=512
        ids=np.zeros((len(flat),width),dtype=np.int32)
        for i,w in enumerate(flat):
            ids[i,:len(w)]=np.frombuffer(w,np.uint8).astype(np.int32)+1
        self.ids=torch.from_numpy(ids).cuda()
        self.lengths=torch.tensor(list(map(len,flat)),device="cuda")
        print("fields",len(rows),"windows",len(flat),"max",width,flush=True)

    def batches(self,seed):
        rng=random.Random(seed)
        buckets={}
        for i,(_,_,n) in enumerate(self.groups):
            buckets.setdefault((n+63)//64,[]).append(i)
        output=[]
        for size,idx in sorted(buckets.items()):
            rng.shuffle(idx)
            batch,used=[],0
            for j in idx:
                n=self.groups[j][1]
                if batch and (used+n>min(384,2048//size)):
                    output.append(batch)
                    batch,used=[],0
                batch.append(j)
                used+=n
            if batch:
                output.append(batch)
        rng.shuffle(output)
        return output

    def predict(self,model,batch):
        windows,owners=[],[]
        width=0
        for i,j in enumerate(batch):
            start,n,length=self.groups[j]
            windows.extend(range(start,start+n))
            owners.extend([i]*n)
            width=max(width,length)
        ids=torch.tensor(windows,device="cuda")
        width=64*((width+63)//64)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.training):
            out=model(self.ids[ids,:width],self.lengths[ids])
        return _max_per_text(out.float(),torch.tensor(owners,device="cuda"),len(batch))


def train(arch,seed,tr,va,smoke=False):
    torch.manual_seed(seed)
    model=ByteModel(arch).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01,fused=True)
    plans=[tr.batches(seed*100+i) for i in range(1 if smoke else 12)]
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0015,total_steps=sum(map(len,plans)),pct_start=.1)
    y=torch.tensor([r["label"] for r in tr.rows],device="cuda",dtype=torch.float32)
    masks=torch.tensor([r["mask"] for r in tr.rows],device="cuda")
    langs=((masks[:,None]>>torch.arange(13,device="cuda"))&1).float()
    clock=time.monotonic()
    for ep,batches in enumerate(plans):
        model.train()
        loss_sum=0.
        for batch in batches:
            pred=tr.predict(model,batch)
            bce=F.binary_cross_entropy_with_logits(pred[:,0],y[batch],reduction="none")
            loss=((1-torch.exp(-bce))*bce).mean()+.3*F.binary_cross_entropy_with_logits(pred[:,1:],langs[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            loss_sum+=loss.item()*len(batch)
        print(arch,seed,ep+1,round(loss_sum/len(y),5),round(time.monotonic()-clock,1),"s",flush=True)
    model.eval()
    score=np.full(len(va.rows),np.nan,dtype=np.float32)
    with torch.inference_mode():
        for batch in va.batches(0):
            score[batch]=va.predict(model,batch)[:,0].cpu().numpy()
    assert np.isfinite(score).all()
    score[[not r["active"] for r in va.rows]]=-np.inf
    if not smoke:
        save_file(model.state_dict(),str(HERE/f"{arch}_{seed}.safetensors"))
        np.save(HERE/f"{arch}_{seed}.npy",score)
    print(arch,seed,"done",round(time.monotonic()-clock,1),"s",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    smoke="--smoke" in sys.argv
    tr,va=(Fields(read(n)[:2700] if smoke else read(n)) for n in ("fit","score"))
    for seed in ([1] if smoke else [1,2,3]):
        for model in ("cnn","transformer"):
            train(model,seed,tr,va,smoke)
