import json,pickle,sys,time
from train_shell_field_encoder import P, SEED, Encoder, Attention, tensorize, torch, nn, F, np, save_file


class RequestNet(nn.Module):
    def __init__(self,tags,attention):
        super().__init__()
        self.tags=nn.Embedding(tags+1,4,padding_idx=0)
        self.names=nn.Embedding(258,12,padding_idx=0)
        self.fields=nn.Sequential(nn.Linear(65+24+12,48),nn.LayerNorm(48),nn.GELU())
        self.attention=attention
        if attention:
            self.slots=nn.Parameter(torch.randn(1,8,48)*.1)
            self.read=nn.MultiheadAttention(48,4,batch_first=True)
            self.block=Attention(48)
        else:
            self.mix=nn.Sequential(nn.Linear(48,48),nn.GELU(),nn.Linear(48,48))
        self.head=nn.Sequential(nn.Linear(97,48),nn.GELU(),nn.Dropout(.15),nn.Linear(48,1))

    def forward(self,val,key,meta,ok):
        kn=self.names(key).sum(-2)/key.ne(0).sum(-1,keepdim=True).clamp_min(1)
        x=self.fields(torch.cat((val,kn,self.tags(meta).flatten(-2)),dim=2))
        top=val[:,:,64].masked_fill(~ok,-torch.inf).amax(1,keepdim=True)
        if self.attention:
            q=self.slots.expand(len(x),-1,-1)
            x=q+self.read(q,x,x,key_padding_mask=~ok,need_weights=False)[0]
            ok=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
            x=self.block(x,ok)
        else:
            x=x+self.mix(x)
        avg=(x*ok[...,None]).sum(1)/ok.sum(1,keepdim=True)
        peak=x.masked_fill(~ok[...,None],-torch.inf).amax(1)
        return self.head(torch.cat((avg,peak,top),1)).flatten()


class Requests:
    def __init__(self,rows):
        self.rows=rows
        self.n=np.array([len(r["fields"]) for r in rows])
        self.start=self.n.cumsum()-self.n
        fields=[f for r in rows for f in r["fields"]]
        self.val=torch.tensor([f[0] for f in fields],device="cuda")
        self.key=torch.tensor(tensorize([f[1] for f in fields]),device="cuda",dtype=torch.int32)
        self.meta=torch.tensor([f[2] for f in fields],device="cuda",dtype=torch.int32)
        self.label=torch.tensor([r["label"] for r in rows],dtype=torch.float32,device="cuda")
        self.train=np.array([r["train"] for r in rows])

    def batches(self,training,seed):
        rng=np.random.default_rng(seed)
        ids=np.flatnonzero(self.train==training)
        rng.shuffle(ids)
        order=ids[np.argsort(self.n[ids],kind="stable")]
        batches=[]
        j=0
        for i,k in enumerate(order):
            if i>j and (i-j>=192 or (i-j+1)*self.n[k]>6500):
                batches.append(order[j:i])
                j=i
        batches.append(order[j:])
        rng.shuffle(batches)
        return batches

    def fetch(self,batch,h):
        n=self.n[batch]
        p=np.arange(int(n.max()))[None,:]
        ok=p<n[:,None]
        idx=torch.as_tensor(np.where(ok,self.start[batch,None]+p,0),device="cuda")
        return h[self.val[idx]],self.key[idx],self.meta[idx],torch.as_tensor(ok,device="cuda")


def train(data,h,tags,attn,name):
    torch.manual_seed(SEED)
    net=RequestNet(tags,attn).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True)
    epochs=4
    steps=data.batches(True,SEED)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*len(steps))
    start=time.monotonic()
    for ep in range(epochs):
        agg=torch.zeros((),device="cuda")
        batches=data.batches(True,SEED+ep)
        assert len(batches)==len(steps)
        for batch in batches:
            logits=net(*data.fetch(batch,h))
            loss=F.binary_cross_entropy_with_logits(logits,data.label[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            agg+=loss.detach()*len(batch)
        print(name,ep+1,round(agg.item()/data.train.sum(),5),round(time.monotonic()-start,1),flush=True)
    net.eval()
    with torch.inference_mode():
        scores=torch.full_like(data.label,torch.nan)
        for batch in data.batches(False,0):
            scores[batch]=net(*data.fetch(batch,h))
        out=scores.cpu().numpy()[~data.train]
    assert np.isfinite(out).all()
    save_file(net.state_dict(),str(P/(name+".safetensors")))
    np.save(P/(name+"_scores.npy"),out)
    show(name,out,data)


def show(name,out,data):
    rows=[r for r in data.rows if not r["train"]]
    score=metrics(rows,out,.005)
    print(name,{k:score[k]["pct"] for k in ["recall","fpr","unseen","long_miss"]},flush=True)


def metrics(rows,s,budget):
    cal=np.array([r["cal"] for r in rows])
    a=np.array([bool(r["label"]) for r in rows])
    unseen=a & np.array([r["source"] in ("internet_noise","http_tarpit","indonesia_web_logs") for r in rows])
    long=a & np.array([r["long"] for r in rows])
    b=~a & ~cal
    assert (a.sum(),b.sum(),cal.sum(),unseen.sum(),long.sum())==(1415,13251,7083,408,71)
    cut=float(np.sort(s[cal])[::-1][int(cal.sum()*budget)])
    pred=s>cut
    boundary=np.sort(s[b])[::-1][int(b.sum()*budget)]
    fraction=(budget*b.sum()-(s[b]>boundary).sum())/(s[b]==boundary).sum()
    matched=(s>boundary)+fraction*(s==boundary)
    assert np.isclose(matched[b].mean(),budget)
    res=dict(cutoff=cut)
    for k,mask in dict(recall=a,cal=cal,fpr=b,unseen=unseen,long_miss=long,
                       novel=a & np.array([r["novel"] for r in rows]),
                       technical=b & np.array([r["source"] in ("source_code","tldr_pages","github_docs","ghsa_advisories") for r in rows])).items():
        x=(~pred if k=="long_miss" else pred)[mask]
        y=(1-matched if k=="long_miss" else matched)[mask]
        res[k]=dict(n=int(mask.sum()),count=int(x.sum()),pct=round(100*float(x.mean()),4),matched_pct=round(100*float(y.mean()),4))
    return res


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.05)
    with (P/"local_rows.bin").open("rb") as f:rows,values,tags=pickle.load(f)
    data=Requests(rows)
    for enc in sys.argv[1:]:
        h=torch.from_numpy(np.load(P/(enc+".npy"))).cuda()
        if enc in ("cnn","transformer"):
            base=h[data.val,64].cpu().numpy()
            out=np.maximum.reduceat(base,data.start)[~data.train]
            np.save(P/(enc+"_max_scores.npy"),out)
            show(enc+"_max",out,data)
        for attn in ([True] if enc.startswith("transformer") else [True,False]):
            name=enc+("_attention" if attn else "_pool")
            train(data,h,tags,attn,name)
