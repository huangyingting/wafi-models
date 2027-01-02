"""Offline DeBERTa baseline with field-level max pooling at train and score time."""
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_model
from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from wafi_models.waf_attack.student_ngram_mlp import _max_per_text
from wafi_models.waf_attack.teacher_deberta import MultiTaskDebertaTeacher
from build_context_width_splits import W, read
from tokenize_deberta_windows import BASE


class Data:
    def __init__(self, split):
        data = read(split+"_tokens")
        self.owner = np.array([x["owner"] for x in data])
        self.size = np.array([len(x["ids"]) for x in data])
        self.n = np.bincount(self.owner)
        self.starts = np.cumsum(self.n)-self.n
        self.width = np.maximum.reduceat(self.size,self.starts)
        self.ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x["ids"],dtype=torch.int32) for x in data],batch_first=True).cuda()
        assert np.all(self.owner[1:]>=self.owner[:-1])

    def batches(self,seed,limit=8192):
        rng = random.Random(seed)
        fields = sorted(rng.sample(range(len(self.n)),len(self.n)), key=lambda i:(self.width[i]+31)//32)
        batches, batch, count = [], [], 0
        for i in fields:
            if batch and ((count+self.n[i])*self.width[i] > limit or len(batch)>=128):
                batches.append(batch)
                batch, count = [], 0
            batch.append(i)
            count += self.n[i]
        if batch:
            batches.append(batch)
        rng.shuffle(batches)
        return batches

    def forward(self,model,batch):
        indices = np.concatenate([np.arange(self.starts[i], self.starts[i]+self.n[i]) for i in batch])
        owners = torch.as_tensor(np.repeat(np.arange(len(batch)),self.n[batch]),device="cuda")
        ids = self.ids[torch.as_tensor(indices,device="cuda"), :int(self.size[indices].max())].long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, langs = model(ids,ids.ne(0).long())
        out = torch.cat([(logits[:,1]-logits[:,0])[:,None],langs],dim=1).float()
        return _max_per_text(out,owners,len(batch))


def fit(seed,train,val,rows,active,smoke):
    torch.manual_seed(seed)
    base = AutoModelForSequenceClassification.from_pretrained(BASE, local_files_only=True,dtype=torch.float32,num_labels=2)
    model = MultiTaskDebertaTeacher(base,base.config.hidden_size).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01,fused=True)
    y = torch.tensor([float(x["label"]) for x in rows],device="cuda")
    masks = torch.tensor([x["mask"] for x in rows],device="cuda")
    langs = ((masks[:,None] >> torch.arange(13,device="cuda")) & 1).float()
    epochs = 1 if smoke else 3
    steps = epochs*len(rows)//96
    sched = get_cosine_schedule_with_warmup(opt,int(.06*steps),steps)
    clock = time.monotonic()
    for ep in range(epochs):
        batches = train.batches(100*seed+ep)
        if smoke:
            batches = [batches[0], [int(train.n.argmax())], max(batches,key=len)]
        model.train()
        acc, total, loss_sum = 0,0,0.
        opt.zero_grad(set_to_none=True)
        for step,batch in enumerate(batches,1):
            pred = train.forward(model,batch)
            ce = F.binary_cross_entropy_with_logits(pred[:,0], y[batch], reduction="none")
            loss = ((1.-torch.exp(-ce)).clamp_min(1e-6).pow(1.5)*ce).mean()
            loss = loss+.3*F.binary_cross_entropy_with_logits(pred[:,1:],langs[batch])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            (loss*len(batch)).backward()
            acc += len(batch)
            total += len(batch)
            loss_sum += loss.item()*len(batch)
            if acc>=96 or step==len(batches):
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(acc)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
            if step in (1,50,len(batches)) or step%300==0:
                print(seed,ep+1,step,len(batches),total,"loss",round(loss_sum/total,5),
                      "sec",round(time.monotonic()-clock,1),"peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        assert smoke or total==len(rows)
    model.eval()
    scores = np.full(len(active),np.nan)
    with torch.inference_mode():
        for ids in (val.batches(0,16384) if not smoke else [[0,1,2,int(val.n.argmax())]]):
            scores[ids] = val.forward(model,ids)[:,0].cpu().numpy()
            assert np.isfinite(scores[ids]).all()
    if not smoke:
        assert np.isfinite(scores).all()
        save_model(model, str(W/f"teacher512_{seed}.safetensors"))
        np.save(W/f"teacher512_{seed}.npy", np.where(active,scores,-np.inf))
    print(seed,"finished",round(time.monotonic()-clock,1),"s",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.24)
    train,val=Data("fit"),Data("score")
    rows=read("fit")
    active=np.array([x["active"] for x in read("score")])
    assert len(rows)==len(train.n) and len(active)==len(val.n)
    smoke="--smoke" in sys.argv
    for seed in ([1] if smoke else [1,2,3]):
        fit(seed,train,val,rows,active,smoke)
