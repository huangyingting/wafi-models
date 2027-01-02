"""Single-seed Shell loss trials. Same training IDs, minibatches, frozen CNN and head size."""
import os
from pathlib import Path
import sys,hashlib,json,pickle,time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_model

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
P = WORK / "shelltrain"
OLD = WORK / "shellpilot"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shell_request_pooling"))
from train_shell_request_head import Requests,RequestNet,metrics,SEED
from train_shell_field_encoder import Encoder,reduce_max

def sha(f):
    with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()


def get_data():
    with (OLD/"local_rows.bin").open("rb") as f:rows,values,tags=pickle.load(f)
    train=[r for r in rows if r["train"]]
    val=[r for r in rows if not r["train"]]
    assert (len(train),sum(r['label'] for r in train),len(val))==(14490,2490,21749)
    assert not {r['group'] for r in train}&{r['group'] for r in val}
    assert not {r["group"] for r in val if r["cal"]}&{r["group"] for r in val if not r["cal"]}
    return rows,tags


@torch.inference_mode()
def score(net,data,h,name):
    net.eval()
    out=torch.full_like(data.label,torch.nan)
    for batch in data.batches(False,0):
        out[batch]=net(*data.fetch(batch,h))
    z=out.cpu().numpy()[~data.train]
    assert np.isfinite(z).all()
    val=[r for r in data.rows if not r["train"]]
    result=metrics(val,z,.005)
    save_file(net.state_dict(),str(P/f"{name}.safetensors"))
    np.save(P/f"{name}.npy",z)
    print(name,"FPR, recall, unseen, long_miss",*[result[k]['pct'] for k in ('fpr','recall','unseen','long_miss')],
          "matched",*[result[k]['matched_pct'] for k in ('recall','unseen','long_miss')],flush=True)
    return z


def criterion(pred,y,mode,neg,pos):
    ce=F.binary_cross_entropy_with_logits(pred,y,reduction="none")
    if mode=="focal":
        return (ce*(1-torch.exp(-ce))).mean()
    if mode=="hard" and neg.size:
        high=ce[neg].topk(max(1,len(neg)//5)).values
        return (ce.sum()+2*high.sum())/(len(ce)+2*len(high))
    if mode=="rank" and neg.size and pos.size:
        high=pred[neg].topk(max(1,len(neg)//10)).values
        rank=F.softplus(1.+high[None]-pred[pos,None]).mean()
        return ce.mean()+.2*rank
    return ce.mean()


def train(name,data,h,tags):
    torch.manual_seed(SEED)
    net=RequestNet(tags,False).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True)
    batches=[data.batches(True,SEED+i) for i in range(4)]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,sum(map(len,batches)))
    y=data.label.cpu().numpy()
    rng=torch.Generator(device="cuda").manual_seed(SEED)
    start=time.monotonic()
    for ep,plan in enumerate(batches):
        total=torch.zeros((),device="cuda")
        for ids in plan:
            val,key,meta,ok=data.fetch(ids,h)
            if name=="mask":
                hide=torch.rand((len(ids),1,1),device="cuda",generator=rng)<.30
                key=key.masked_fill(hide,0)
                meta=meta.masked_fill(hide,0)
            z=net(val,key,meta,ok)
            loss=criterion(z,data.label[ids],name,np.flatnonzero(y[ids]==0),np.flatnonzero(y[ids]==1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            total+=loss.detach()*len(ids)
        print(name,ep+1,round(total.item()/data.train.sum(),5),round(time.monotonic()-start,1),flush=True)
    out=score(net,data,h,name)
    if name=="base":
        old=np.load(OLD/"cnn_syntax_pool_scores.npy")
        print("control max logit difference",abs(out-old).max(),flush=True)
        assert np.corrcoef(out,old)[0,1]>.99


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.05)
    rows,tags=get_data()
    data=Requests(rows)
    h=torch.from_numpy(np.load(OLD/"cnn_syntax.npy")).cuda()
    for name in ("base","hard","rank","mask","focal"):
        train(name,data,h,tags)
