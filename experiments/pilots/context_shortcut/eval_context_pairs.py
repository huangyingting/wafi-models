import os
import collections,json,random,re,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_context_shortcut import Model,W
from wafi_models.common.data import load_ml_split
from wafi_models.waf_attack.student_ngram_mlp import StudentScorer
RICH=re.compile(r"(?:^|[._\[-])(?:body|content|contents|message|msg|text|desc|description|comment|comments|note|notes|query|sql|code|script|html|template|markdown|summary|bio|review|feedback|question|prompt|snippet|expression|formula|statement|article|post)\]?$",re.I)
CK=("method","path","ctype","slot","name","sib")
def auc(a,b):
    v=np.concatenate([a,b]); _,inv,c=np.unique(v,return_inverse=True,return_counts=True); r=(np.cumsum(c)-(c-1)/2)[inv]; return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
if __name__=="__main__":
    J=json.load(open(W/"val.json")); R=random.Random(9); NAT=J["naturals"]; V=J["rows"]; A=[r for r in V if r["label"]]; B=[r for r in V if not r["label"]]
    main=[{"value":r["value"],"label":r["label"],"src":r["source"],"sim":r["train_similarity"]} for r in load_ml_split(data_dir=Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v7/ml_v34",split="val")]; TS={r["source"] for r in load_ml_split(data_dir=Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v7/ml_v34",split="train")}
    ctxs={r["c"]:r for r in V if r["how"]=="own"}.values(); rich=[c for c in ctxs if RICH.search(c["name"])]; ident=[c for c in ctxs if re.fullmatch(r"-?\d+|[\w-]{1,20}",c["value"]) and not RICH.search(c["name"])]
    put=lambda c,v:{**{k:c[k] for k in CK},"value":v}; tx=J["texts"]; sql=[t for t in tx if re.match(r"\s*(select|with|insert|update|delete|create)\b",t,re.I)]; oth=[t for t in tx if t not in set(sql)]; R.shuffle(sql); R.shuffle(oth); sql,oth=sql[:600],oth[:1400]
    S={"SQL":(sql,),"text/code":(oth,)}; sets={}
    for k,(t,) in S.items(): sets[k+" in a text field"]=[put(R.choice(rich),v) for v in t]; sets[k+" in an id field"]=[put(R.choice(ident),v) for v in t]
    pool_sib=[s for c in ctxs for s in c["sib"]]; AF=R.sample(A,1500); forged=[{**r,"sib":R.sample(pool_sib,8)} for r in AF for _ in range(10)]; bare=[{"value":r["value"]} for r in A]
    val0=[r for r in main if not r["label"]]; val1=[r for r in main if r["label"]]; res=collections.OrderedDict()
    with ProcessPoolExecutor(12) as pool:
        def scorer(p):
            if p.suffix==".pt": return Model(p,pool)
            s=StudentScorer(p,torch.device("cuda"),pool); return lambda rows:s(["[SLOT:BODY_ARG] [METHOD:POST] "+r["value"] for r in rows])
        for n,ps in(("gw (no pairs)",sorted(Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v7/ckpt/gw".glob("seed*"))),("value only",sorted(W.glob("plain.*.pt"))),("with context",sorted(W.glob("ctx.*.pt")))):
            Z=[]
            for p in ps:
                f=scorer(p); nat=f(NAT); a=f(A); b=f(B); z=collections.OrderedDict()
                for q,l in((.001,"0.1%"),(.005,"0.5%")):
                    t=np.quantile(nat,1-q); z[f"attacks in context, {l}"]=(a>t).mean()
                    if q==.001: continue
                    for h in("append","replace"): z[f"  {h}"]=(a[[r["how"]==h for r in A]]>t).mean()
                    for g in sorted({r["lang"] for r in A}): z[f"  {g}"]=(a[[r["lang"]==g for r in A]]>t).mean()
                    z["FALSE other ordinary value in the field"]=(b[[r["how"]!="own" for r in B]]>t).mean(); z["FALSE real value of the field"]=(b[[r["how"]=="own" for r in B]]>t).mean()
                    sc={k:f(v) for k,v in sets.items()}
                    for k,v in sc.items(): z["FLAGGED "+k]=(v>t).mean()
                    for k in S: z[f"TELLS APART {k}: id over text field"]=auc(sc[k+" in an id field"],sc[k+" in a text field"])
                    af=f(AF); z["attacks before forging siblings"]=(af>t).mean(); z["  worst of 10 forged"]=(f(forged).reshape(-1,10).min(1)>t).mean()
                m0,m1=f(val0),f(val1); tt=[np.quantile(m0,1-q) for q in(.001,.005)]; U=np.array([r["src"] not in TS for r in val1]); N=np.array([(9 if r["sim"] is None else r["sim"])<.5 for r in val1])
                for l,t in zip(("0.1%","0.5%"),tt): z[f"old val, no context, {l}"]=(m1>t).mean(); z[f"  novel, {l}"]=(m1[N]>t).mean(); z[f"  unseen sources, {l}"]=(m1[U]>t).mean()
                Z.append(z)
            res[n]=Z
    print("natural",len(NAT),"pair attacks",len(A),"rich contexts",len(rich),"id contexts",len(ident),"sql",len(sql),"other",len(oth)); print("%-44s"%""+"".join("%-24s"%n for n in res))
    for k in next(iter(res.values()))[0]: print("%-44s"%k+"".join("%-24s"%("%.1f (%.1f-%.1f)"%tuple(100*f([z[k] for z in Z]) for f in(np.mean,min,max))) for Z in res.values()))
    json.dump(res,open(W/"score.json","w"))
