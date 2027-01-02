import os
import collections,json,random,re,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_context_shortcut import Model,W
from eval_context_pairs import auc
from wafi_models.common.data import load_ml_split
GROUPS=(("value only","plain2.*.pt"),("all context","ctx2.*.pt"),("no neighbours","nosib2.*.pt"),("name only","name2.*.pt"))+tuple(a.split("=") for a in sys.argv[1:])
def path_tricks(p):
    a=p.rstrip("/"); return [a+"/",a+";description=1",a+"/.",p.replace("/","//",1),"/./"+p.lstrip("/"),"/content/.."+p,"/comments/description/text/../../.."+p,a+"/;note"]
if __name__=="__main__":
    J=json.load(open(W/"val.json")); X=json.load(open(W/"val2.json")); NAT=J["naturals"]; A=[r for r in J["rows"] if r["label"]]; R=random.Random(9); last=lambda n:re.sub(r"\d+","0",n.rsplit(".",1)[-1]).lower()
    seen={last(r["name"]) for r in json.load(open(W/"train2.json"))}; bel=[r for r in X if r["how"]=="belongs"]; mis=[r for r in X if r["how"]=="misplaced"]; new=np.array([last(r["name"]) not in seen for r in mis]); newb=np.array([last(r["name"]) not in seen for r in bel]); oth=[r for r in X if r["label"]==0 and r["how"]!="belongs"]
    main=load_ml_split(data_dir=Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v7/ml_v34",split="val"); m0=[{"value":r["value"]} for r in main if not r["label"]]; m1=[{"value":r["value"]} for r in main if r["label"]]; nov=np.array([(9 if r["train_similarity"] is None else r["train_similarity"])<.5 for r in main if r["label"]])
    sibs=[s for r in J["rows"] if r["how"]=="own" for s in r["sib"]]; F=R.sample(mis,min(500,len(mis))); FA=R.sample(A,500); CT=["-","application/json","application/x-www-form-urlencoded","multipart/form-data","text/plain","text/xml","text/markdown","text/html"]
    forge={"neighbours":lambda r:[{**r,"sib":R.sample(sibs,8)} for _ in range(8)],"content type":lambda r:[{**r,"ctype":c} for c in CT],"path":lambda r:[{**r,"path":p[:120]} for p in path_tricks(r["path"])],"all three":lambda r:[{**r,"sib":R.sample(sibs,8),"ctype":c,"path":p[:120]} for c,p in zip(CT,path_tricks(r["path"]))]}
    fm={k:[x for r in F for x in f(r)] for k,f in forge.items()}; fa=[x for r in FA for x in forge["all three"](r)]; res=collections.OrderedDict(); print("belongs, unseen names",newb.sum(),len({last(r["name"]) for r,n in zip(bel,newb) if n}),"misplaced, unseen names",new.sum())
    with ProcessPoolExecutor(12) as pool:
        for n,g in GROUPS:
            Z=[]
            for p in sorted(W.glob(g)):
                f=Model(p,pool); nat,a,b,m,o,z0,z1=(f(x) for x in(NAT,A,bel,mis,oth,m0,m1)); z=collections.OrderedDict(); z["TELLS code apart by its place"]=auc(m,b); z["  field names never seen in training"]=auc(m[new],b[newb])
                for l,q in(("default",.001),("strict",.005)):
                    t=np.quantile(nat,1-q); z[f"{l}: attacks blocked"]=(a>t).mean(); z[f"{l}: code in a wrong field flagged"]=(m>t).mean(); z[f"{l}: FALSE code where it belongs"]=(b>t).mean(); z[f"{l}: FALSE ordinary values, same fields"]=(o>t).mean()
                z["strict, 500 misplaced: before forging"]=(f(F)>t).mean()
                for k,v in fm.items(): z[f"  worst of 8, forged {k}"]=(f(v).reshape(-1,8).min(1)>t).mean()
                z["strict, 500 attacks: before forging"]=(f(FA)>t).mean(); z["  attacks, worst of 8, forged all three"]=(f(fa).reshape(-1,8).min(1)>t).mean()
                for l,q in(("0.1%",.001),("0.5%",.005)): t=np.quantile(z0,1-q); z[f"old val without context, {l}"]=(z1>t).mean(); z[f"  novel, {l}"]=(z1[nov]>t).mean()
                Z.append(z)
            if Z: res[n]=Z
    print("%-44s"%""+"".join("%-22s"%n for n in res))
    for k in next(iter(res.values()))[0]: print("%-44s"%k+"".join("%-22s"%("%.1f (%.1f-%.1f)"%tuple(100*f([z[k] for z in Z]) for f in(np.mean,min,max))) for Z in res.values()))
