"""Same raw token stream, architecture and optimizer. Change only attention boundaries or Host visibility."""
import json,sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.attention.varlen import varlen_attn
from safetensors.torch import save_file
from pack_request_tokens import P,W,sha

SEED=71
EPOCHS=4
D=32


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,D*3)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))

    def forward(self,x,cs,ss,cu,bound):
        q,k,v=self.qkv(self.norm(x)).view(-1,3,4,8).unbind(1)
        def rotate(z):
            u,w=z.chunk(2,dim=-1)
            return torch.cat([u*cs-w*ss,u*ss+w*cs],-1).to(z.dtype)
        q,k=rotate(q),rotate(k)
        if x.is_cuda:
            z=varlen_attn(q,k,v,cu,cu,bound,bound)
        else:
            # Mask each CPU window by exact field boundaries for the independent control.
            outputs=[]
            for start,end,mask in cu:
                args=[m[start:end].transpose(0,1).unsqueeze(0) for m in (q,k,v)]
                a=F.scaled_dot_product_attention(*args,attn_mask=mask)
                outputs.append(a.squeeze(0).transpose(0,1))
            z=torch.cat(outputs)
        x=x+self.out(z.reshape(-1,D))
        return x+self.ff(x)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(258+len(json.loads((P/"vocab.json").read_text())),D)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.norm=nn.LayerNorm(D)
        self.head=nn.Sequential(nn.Linear(2*D,48),nn.GELU(),nn.Dropout(.1),nn.Linear(48,1))
        angle=torch.arange(W)[:,None]*torch.exp(-np.log(10000.)*torch.arange(4)/4)
        self.register_buffer("cs",angle.cos()[:,None,:],persistent=False)
        self.register_buffer("ss",angle.sin()[:,None,:],persistent=False)

    def forward(self,x,pos,cu,bound,wid,owner,nwin,nreq):
        z=self.emb(x)
        cs,ss=self.cs[pos],self.ss[pos]
        for layer in self.blocks:z=layer(z,cs,ss,cu,bound)
        z=self.norm(z)
        ix=wid[:,None].expand_as(z)
        peak=z.new_full((nwin,D),-torch.inf).scatter_reduce_(0,ix,z,reduce="amax",include_self=False)
        avg=z.new_zeros((nwin,D)).scatter_reduce_(0,ix,z,reduce="mean",include_self=False)
        scores=self.head(torch.cat([avg,peak],1)).flatten().float()
        return scores.new_full((nreq,),-torch.inf).scatter_reduce_(0,owner,scores,reduce="amax",include_self=False)


def spans(start,count):
    owners=np.repeat(np.arange(len(start)),count)
    return (start-count.cumsum()+count)[owners]+np.arange(len(owners)),owners


class Dataset:
    def __init__(self,split):
        path=P/(split+".npz")
        assert sha(path)==json.loads((P/"design.json").read_text())["info"][split]["hash"]
        with np.load(path) as t:
            self.n=t["n"];self.w=t["w"];self.c=t["c"];self.seg=t["seg"]
            self.x=torch.from_numpy(t["x"]).cuda().int()
            self.hide=self.x.masked_fill(torch.from_numpy(t["host"]).cuda(),257)
            self.y=torch.from_numpy(t["y"]).cuda()
        self.first=self.n.cumsum()-self.n
        self.tstart=self.w.cumsum()-self.w
        self.sstart=self.c.cumsum()-self.c
        self.tokens=np.add.reduceat(self.w,self.first)
        assert self.w.sum()==len(self.x)==self.seg.sum() and self.n.sum()==len(self.w)
        assert np.array_equal(np.add.reduceat(self.seg,self.sstart),self.w)

    def batches(self,seed):
        ids=np.arange(len(self.n))
        if seed:ids=np.random.default_rng(seed).permutation(ids)
        # Bound packed work without splitting any request between gradient steps.
        groups=[];start=0;used=0
        for j,i in enumerate(ids):
            if used and (used+self.tokens[i]>170000 or j-start>=96):
                groups.append(ids[start:j]);start=j;used=0
            used+=self.tokens[i]
        groups.append(ids[start:])
        return groups

    def batch(self,ids,mode):
        win,owner=spans(self.first[ids],self.n[ids])
        sizes=self.w[win]
        lengths=sizes
        if mode=="blocked":
            idx,_=spans(self.sstart[win],self.c[win])
            lengths=self.seg[idx]
        cu=torch.as_tensor(np.r_[0,lengths.cumsum()].astype(np.int32),device="cuda")
        n=int(sizes.sum())
        def gpu(x):return torch.as_tensor(x,device="cuda")
        wi=torch.repeat_interleave(torch.arange(len(win),device="cuda"),gpu(sizes),output_size=n)
        pos=torch.arange(n,device="cuda")-gpu(sizes.cumsum()-sizes)[wi]
        x=(self.hide if mode=="nohost" else self.x)[gpu(self.tstart[win])[wi]+pos]
        return x,pos,cu,int(lengths.max()),wi,gpu(owner),len(win),len(ids)


def train(tr,va,mode):
    torch.manual_seed(SEED)
    t=time.monotonic()
    net=Network().cuda()
    plans=[tr.batches(SEED+ep) for ep in range(EPOCHS)]
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=sum(map(len,plans)),pct_start=.12)
    print(mode,"steps",list(map(len,plans)),"parameters",sum(p.numel() for p in net.parameters()),flush=True)
    for ep,batches in enumerate(plans):
        net.train()
        agg=torch.zeros((),device="cuda")
        for i,ids in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=net(*tr.batch(ids,mode))
                loss=F.binary_cross_entropy_with_logits(pred,tr.y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            agg+=loss.detach()*len(ids)
            if i==0 or i+1==len(batches):
                print(mode,ep+1,i+1,round(agg.item()/sum(map(len,batches[:i+1])),5),round(time.monotonic()-t,1),
                      "peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    net.eval()
    save_file(net.state_dict(),str(P/f"{mode}.safetensors"))
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        y=torch.full_like(va.y,torch.nan)
        for ids in va.batches(0):y[ids]=net(*va.batch(ids,mode))
        assert torch.isfinite(y).all()
        np.save(P/f"{mode}.npy",y.cpu().numpy())
    print(mode,"done",round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.09)
    tr,va=Dataset("train"),Dataset("val")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for mode in sys.argv[1:]:
            assert mode in ("full","blocked","nohost")
            train(tr,va,mode)
