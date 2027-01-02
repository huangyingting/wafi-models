"""train.py MODE SEED: MODE `plain` sees the value only, `ctx` also the method, path, content type, field name and siblings.
Both train on the same rows: ml_v34 (no context there: its attacks have invented ones) and the pairs."""
import os
import json,random,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, yaml
from wafi_models.common.data import load_ml_split
from wafi_models.waf_attack.features import FeatureSpec,featurize,hash_ngrams
from wafi_models.waf_attack.student_ngram_mlp import NUM_LANGS,BagStore,WafiAttackStudent,_augmented_bags,_init_worker,_max_per_text,drop_ngrams
WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")); W = WORK / "v8ctx"; NB=32768; CD=32
def ctx_bags(r,spec,mode="ctx"):
    """Two bags: the field's name, and the rest of the request."""
    s=FeatureSpec(**{**spec.to_config(),"num_buckets":NB}); sib="\n".join(f"{n}={v}" for n,v in r["sib"]) if mode=="ctx" else ""
    return hash_ngrams(f"^{r['slot']}:{r['name']}$".encode(),s),hash_ngrams(("-" if mode=="name" else f"{r['method']} {r['path']}\n{r['ctype']}\n{sib}").encode("utf-8","replace")[:700],s)
class Ctx(nn.Module):
    def __init__(self,spec,m):
        super().__init__(); d=m["embed_dim"]; self.base=WafiAttackStudent(spec.num_buckets,d,m["hidden_dim"],init_std=m["init_std"])
        self.cn=nn.Embedding(NB,CD); self.cr=nn.Embedding(NB,CD); [nn.init.normal_(e.weight,std=.01) for e in(self.cn,self.cr)]
        self.fc1=nn.Linear(2*d+2*CD,m["hidden_dim"]); self.fc2=nn.Linear(m["hidden_dim"],1+NUM_LANGS); self.skip=nn.Linear(2*d+2*CD,1+NUM_LANGS,bias=False)
    def ctx(self,bags):
        out=[]
        for e,(i,o) in zip((self.cn,self.cr),bags):
            n=torch.diff(o,append=o.new_tensor([len(i)])).clamp(min=1).unsqueeze(1).float(); out.append(F.embedding_bag(i,e.weight,o,mode="sum")/n.sqrt())
        return torch.cat(out,-1)
    def forward(self,i,o,owners,c):
        w=self.base.emb.weight; n=torch.diff(o,append=o.new_tensor([len(i)])).clamp(min=1).unsqueeze(1).float()
        p=torch.cat([F.embedding_bag(i,w,o,mode="sum")/n.sqrt(),F.embedding_bag(i,w,o,mode="max"),c[owners]],-1); return self.fc2(F.silu(self.fc1(p)))+self.skip(p)
class CtxStore:
    """Bags of the distinct contexts on the device; index -1 is a request without context."""
    def __init__(self,rows,spec,dev,mode="ctx"):
        self.dev=dev; key={}; self.of=np.full(len(rows),-1); B=[[],[]]
        for i,r in enumerate(rows):
            if "name" not in r: continue
            k=json.dumps([r["method"],r["path"],r["ctype"],r["slot"],r["name"],r["sib"]])
            if k not in key: key[k]=len(key); [b.append(x) for b,x in zip(B,ctx_bags(r,spec,mode))]
            self.of[i]=key[k]
        self.of=torch.tensor(self.of,device=dev); self.b=[]
        for x in B:
            n=torch.tensor([0]+[len(v) for v in x],device=dev); self.b.append((torch.tensor(np.concatenate(x) if x else np.zeros(0,np.int32),device=dev),torch.cumsum(n,0)-n,n))
    def get(self,ids,p_drop=0.0,p_gram=0.0):
        k=self.of[ids]+1; k=torch.where(torch.rand(len(k),device=self.dev)<p_drop,0,k) if p_drop else k; out=[]
        for flat,start,n in self.b:
            l=n[k]; e=torch.cumsum(l,0); i=flat[torch.arange(int(e[-1]),device=self.dev)+torch.repeat_interleave(start[k]-(e-l),l)]; out.append(drop_ngrams(i,e-l,p_gram) if len(i) else (i,e-l))
        return out
class Model:
    """Scores rows ({value, and a context or none}) with a trained checkpoint."""
    def __init__(self,path,pool,dev=torch.device("cuda")):
        c=torch.load(path,weights_only=False); self.mode=c["mode"]; self.spec=FeatureSpec(**c["spec"]); self.pool,self.dev=pool,dev; self.m=(Ctx(self.spec,c["m"]) if self.mode!="plain" else WafiAttackStudent(self.spec.num_buckets,c["m"]["embed_dim"],c["m"]["hidden_dim"])).to(dev); self.m.load_state_dict(c["state"]); self.m.eval()
    @torch.no_grad()
    def __call__(self,rows):
        P="[SLOT:BODY_ARG] [METHOD:POST] "; st=BagStore(featurize([P+r["value"] for r in rows],self.spec,pool=self.pool),self.dev); C=CtxStore(rows,self.spec,self.dev,self.mode) if self.mode!="plain" else None; out=[]
        for a in range(0,len(rows),2048):
            ids=torch.arange(a,min(a+2048,len(rows)),device=self.dev); i,o,own=st.gather(ids); z=self.m(i,o,own,self.m.ctx(C.get(ids))) if C else self.m(i,o); out.append(_max_per_text(z[:,:1],own,len(ids))[:,0].float().cpu().numpy())
        s=np.concatenate(out); return np.where([len(r["value"])<4 for r in rows],-99.0,s)
if __name__=="__main__":
    MODE,SEED=sys.argv[1],int(sys.argv[2]); TAG=sys.argv[3] if len(sys.argv)>3 else ""; t0=time.time(); dev=torch.device("cuda"); cfg=yaml.safe_load(Path(__file__).resolve().parents[3] / "configs/waf_attack_student_v6.yaml".read_text()); spec=FeatureSpec.from_config(cfg["features"]); tr,m,aug=cfg["training"],{**cfg["model"]},cfg["augmentation"]
    torch.manual_seed(SEED); rows=[{"value":r["value"],"label":r["label"],"lang_mask":r["lang_mask"],"w":r["sample_weight"]} for r in load_ml_split(data_dir=WORK / "v7/ml_v34",split="train")]; n0=len(rows); rows+=[{**r,"w":1.0} for r in json.load(open(W/"train.json"))["rows"]+(json.load(open(W/f"train{TAG}.json")) if TAG else [])]
    print(MODE,SEED,"rows",n0,"+",len(rows)-n0,flush=True); P="[SLOT:BODY_ARG] [METHOD:POST] "; texts=[P+r["value"] for r in rows]; y=torch.tensor([float(r["label"]) for r in rows],device=dev); w=torch.tensor([float(r["w"]) for r in rows],device=dev); L=torch.tensor([[float((int(r["lang_mask"])>>b)&1) for b in range(NUM_LANGS)] for r in rows],device=dev)
    model=(Ctx(spec,m) if MODE!="plain" else WafiAttackStudent(spec.num_buckets,m["embed_dim"],m["hidden_dim"],init_std=m["init_std"])).to(dev); C=CtxStore(rows,spec,dev,MODE) if MODE!="plain" else None
    params=[p for n,p in model.named_parameters() if not n.startswith(("base.fc","base.skip"))]; ep,bs=tr["epochs"],tr["batch_size"]; opt=torch.optim.AdamW(params,lr=float(tr["learning_rate"]),weight_decay=float(tr["weight_decay"])); sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=float(tr["learning_rate"]),total_steps=ep*((len(rows)+bs-1)//bs),pct_start=.1)
    with ProcessPoolExecutor(6,initializer=_init_worker,initargs=([r["value"] for r in rows if not r["label"]],spec,aug)) as pool:
        for e in range(ep):
            st=BagStore(pool.map(_augmented_bags,[(hash((SEED,e,i))&0x7FFFFFFF,texts[i:i+2000]) for i in range(0,len(texts),2000)]),dev); model.train(); tot=0.
            for ids in torch.randperm(len(rows),device=dev).split(bs):
                i,o,own=st.gather(ids); i,o=drop_ngrams(i,o,tr["ngram_dropout"]); z=model(i,o,own,model.ctx(C.get(ids,.2,.3))) if C else model(i,o); z=_max_per_text(z,own,len(ids)); b=F.binary_cross_entropy_with_logits(z[:,0],y[ids],reduction="none")
                loss=((1-torch.exp(-b)).clamp(min=1e-6)*b*w[ids]).mean()+.3*F.binary_cross_entropy_with_logits(z[:,1:],L[ids]); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params,2.); opt.step(); sch.step(); tot+=float(loss.detach())*len(ids)
            print("epoch",e+1,"loss %.4f"%(tot/len(rows)),round(time.time()-t0),"s",flush=True); del st
    torch.save({"mode":MODE,"spec":spec.to_config(),"m":m,"state":model.state_dict()},W/f"{MODE}{TAG}.{SEED}.pt"); print("saved",flush=True)
