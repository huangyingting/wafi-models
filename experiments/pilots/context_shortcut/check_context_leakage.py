import os
import collections,json,zlib
import numpy as np, torch
D = os.path.join(os.environ.get("WAFI_WORK", "/data/wafi-work"), "v8ctx", ""); T=json.load(open(D+"train.json"))["rows"]; V=json.load(open(D+"val.json"))["rows"]
P={"method":lambda r:r["method"],"path":lambda r:r["path"],"content-type":lambda r:r["ctype"],"field name":lambda r:r["name"],"sibling names":lambda r:" ".join(sorted(s[0] for s in r["sib"])),"sibling values":lambda r:"|".join(s[1] for s in r["sib"])}
def auc(p,y):
    o=np.argsort(p,kind="stable"); s=p[o]; rank=np.empty(len(p)); _,inv,cnt=np.unique(s,return_inverse=True,return_counts=True); end=np.cumsum(cnt); rank[o]=(end-(cnt-1)/2)[inv]; n=y.sum(); return (rank[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
y=np.array([r["label"] for r in V])
for k,f in P.items():
    a,b=collections.Counter(),collections.Counter(); [(a if r["label"] else b).update([f(r)]) for r in T]; print("%-16s %.3f"%(k,auc(np.array([(a[f(r)]+.375)/(a[f(r)]+b[f(r)]+1) for r in V]),y)))
def bag(r):
    t="\n".join(k+":"+str(f(r)) for k,f in P.items()); return np.unique([zlib.crc32(t[i:i+n].encode())&65535 for n in(3,5) for i in range(len(t)-n+1)])
for name,F in(("all of it, trained",bag),):
    torch.manual_seed(1); E=torch.nn.EmbeddingBag(65536,32,mode="mean").cuda(); H=torch.nn.Sequential(torch.nn.Linear(32,64),torch.nn.SiLU(),torch.nn.Linear(64,1)).cuda(); opt=torch.optim.AdamW([*E.parameters(),*H.parameters()],lr=3e-3); tb=[F(r) for r in T]; vb=[F(r) for r in V]; ty=torch.tensor([float(r["label"]) for r in T]).cuda()
    def run(B): return H(E(torch.tensor(np.concatenate(B)).cuda(),torch.tensor(np.cumsum([0]+[len(b) for b in B[:-1]])).cuda()))[:,0]
    for ep in range(4):
        for i in torch.randperm(len(T)).split(512):
            l=torch.nn.functional.binary_cross_entropy_with_logits(run([tb[j] for j in i]),ty[i.cuda()]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): print("%-16s %.3f"%(name,auc(torch.cat([run(vb[i:i+2000]) for i in range(0,len(vb),2000)]).cpu().numpy(),y)))
