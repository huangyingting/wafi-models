"""Pairs: the same real request with one field ordinary or hostile. 3 attacks and 5 ordinary values for every context,
so the context alone says nothing about the label. Train and val use the dataset's own splits (different sites)."""
import collections,glob,json,os,random,re,sys,zlib
from pathlib import Path
import pyarrow.parquet as pq
from wafi_datasets.core.io_zstd import iter_jsonl_zst
from wafi_datasets.core.taxonomy import is_unmistakable_injection
from wafi_datasets.pipeline.gateway_fields import GatewayFields
SPLIT,N_CTX,PER_GROUP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); _WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")); OUT = _WORK / "v8ctx"; ML = str(_WORK / "v7/ml_v34") + "/"
R=random.Random(f"pairs:{SPLIT}"); NAT=20 if SPLIT=="train" else 150
CARRIER={"openappsec_legit","wamm","openapi_examples","hf_aiwaf","http_fixtures"}
RICH=re.compile(r"(?:^|[._\[-])(?:body|content|contents|message|msg|text|desc|description|comment|comments|note|notes|query|sql|code|script|html|template|markdown|summary|bio|review|feedback|question|prompt|snippet|expression|formula|statement|article|post)\]?$",re.I)
def template(uri):
    p=uri.partition("?")[0]; p=re.sub(r"[0-9a-f]{8}-[0-9a-f-]{20,}|(?<=/)[0-9a-f]{16,}","x",p,flags=re.I); return re.sub(r"\d+","0",p)[:120]
def kind(v):
    if re.fullmatch(r"-?\d+",v): return "int"
    if re.fullmatch(r"-?[\d.,: /-]+",v): return "num"
    if re.match(r"https?://|/|www\.",v): return "url"
    if v[:1] in "{[": return "json"
    if re.fullmatch(r"[A-Za-z_-]{1,24}",v): return "word"
    if " " not in v and len(v)>=16: return "token"
    if " " in v: return "text" if len(v)>=80 else "words"
    return "other"
def last(name): return re.sub(r"\d+","0",name.rsplit(".",1)[-1]).lower()
# 1. Contexts from real traffic
cand=[]; per=collections.Counter(); seen=set(); naturals=[]
with GatewayFields(Path(os.environ["WAFI_FIELDS_BIN"])) as gw:
    for i,r in enumerate(iter_jsonl_zst(Path(f"artifacts/02_splits/{SPLIT}/benign_full.jsonl.zst"))):
        if r["source"] not in CARRIER or not ("=" in r["uri"] or r.get("body")) or r.get("is_large_binary") or len(str(r.get("body") or ""))>60000: continue
        g=str(r["split_group"]); h=zlib.crc32(r["id"].encode())%1000
        if per[g]>=PER_GROUP and h>=NAT: continue
        try: F=[(s,n,v) for s,n,v in gw(r) if s in("query","body_arg") and not n.startswith(("name:","filename:")) and v.strip()]
        except (ValueError,RuntimeError): continue
        if not F or is_unmistakable_injection(r): continue
        ct=next((str(v).split(";")[0].strip().lower() for k,v in r["headers"] if k.lower()=="content-type"),"-"); t=template(r["uri"])
        def ctx(k):
            sib=[(n,v) for j,(s,n,v) in sorted(enumerate(F),key=lambda x:abs(x[0]-k)) if j!=k][:8]
            return {"method":r["method"],"path":t,"ctype":ct,"slot":F[k][0],"name":re.sub(r"\d+","0",F[k][1])[:80],"sib":[[re.sub(r"\d+","0",n)[:40],v[:40]] for n,v in sib]}
        if h<NAT and len(naturals)<60000:
            for k in R.sample(range(len(F)),min(4,len(F))): naturals.append({**ctx(k),"value":F[k][2][:16384],"group":g,"source":r["source"]})
        if per[g]>=PER_GROUP: continue
        order=list(range(len(F))); R.shuffle(order); order.sort(key=lambda k:not RICH.search(F[k][1])); took=0
        for k in order:
            key=(g if r["source"]=="openappsec_legit" else r["source"],t,re.sub(r"\d+","0",F[k][1]))
            if key in seen or len(F[k][2])>2000: continue
            seen.add(key); per[g]+=1; took+=1; cand.append({**ctx(k),"value":F[k][2],"group":g,"source":r["source"]})
            if took>=3: break
R.shuffle(cand); rich=[c for c in cand if RICH.search(c["name"])]; keep=rich[:N_CTX//4]+[c for c in cand if not RICH.search(c["name"])]; keep=keep[:N_CTX]
print(SPLIT,"contexts found",len(cand),"rich",len(rich),"kept",len(keep),"groups",len({c["group"] for c in keep}),"natural values",len(naturals),collections.Counter(c["source"] for c in keep))
# 2. Contents
T=[r for f in sorted(glob.glob(ML+SPLIT+"-0*.parquet")) for r in pq.read_table(f,columns=["value","label","source","surface","langs","lang_mask","is_augmented","param_key"]).to_pylist() if not r["is_augmented"] and not str(r["param_key"]).startswith(("name:","filename:"))]
att=collections.defaultdict(list)
for r in T:
    if r["label"] and r["surface"] in("query","body_arg","cookie","header") and 3<=len(r["value"])<=800: att[r["langs"][0] if r["langs"] else "other"].append(r)
fam=sorted(k for k in att if len(att[k])>=40); wf=[len(att[k])**.5 for k in fam]; print("attack families",{k:len(att[k]) for k in fam})
texts=[r["value"] for r in T if not r["label"] and r["source"] in("text_to_sql","github_docs","source_code","ghsa_advisories","tldr_pages","aya_prompts","database_queries","stackexchange_sql","graphql_queries","search_queries") and 3<=len(r["value"])<=3000]
byname=collections.defaultdict(list); bykind=collections.defaultdict(list)
for c in cand+naturals:
    if len(c["value"])<=2000: byname[last(c["name"])].append((c["group"],c["value"])); bykind[kind(c["value"])].append((c["group"],c["value"]))
# 3. Pairs
rows=[]; how=collections.Counter()
for ci,c in enumerate(keep):
    base={k:c[k] for k in("method","path","ctype","slot","name","sib")}; own=c["value"]; is_rich=bool(RICH.search(c["name"])); vals=[(own,"own")]; used={own}
    for _ in range(200):
        if len(vals)==5: break
        x=R.random(); w="kind"
        if is_rich and x<.6: v,w=R.choice(texts),"text"
        elif x<.5 and len(byname[last(c["name"])])>1: v,w=R.choice(byname[last(c["name"])])[1],"name"
        else: v=R.choice(bykind[kind(own)])[1]
        if R.random()<.2 and len(own)<200: v,w=own+R.choice((""," ","-",","))+R.choice(bykind[R.choice(("word","words","int"))])[1],"join"
        if v in used or not v.strip(): continue
        used.add(v); vals.append((v,w))
    if len(vals)<5: continue
    for v,w in vals: rows.append({"c":ci,**base,"value":v,"label":0,"lang_mask":0,"how":w,"rich":is_rich,"source":c["source"]}); how[w]+=1
    for _ in range(3):
        a=R.choice(att[R.choices(fam,wf)[0]]); v,w=a["value"],"replace"
        if R.random()<.4 and len(own)<200: v,w=own+R.choice((""," ",""))+v,"append"
        rows.append({"c":ci,**base,"value":v,"label":1,"lang_mask":a["lang_mask"],"how":w,"rich":is_rich,"source":c["source"],"asource":a["source"],"lang":(a["langs"] or ["-"])[0]}); how[w]+=1
print("rows",len(rows),"attacks",sum(r["label"] for r in rows),dict(how))
json.dump({"rows":rows,"naturals":naturals,"texts":R.sample(texts,min(4000,len(texts)))},open(OUT/f"{SPLIT}.json","w"),ensure_ascii=False)
for r in R.sample(rows,14): print("  ",r["label"],r["how"],"|",r["method"],r["path"][:50],"|",r["name"][:40],"|",ascii(r["value"][:90]),"| sib",[s[0] for s in r["sib"][:3]])
# 4. The same content where it belongs (0) and where it does not (0.5). Neither content nor context alone tells.
CODE={"text_to_sql":"sql","database_queries":"sql","stackexchange_sql":"sql","source_code":"code","tldr_pages":"shell","graphql_queries":"graphql","query_examples":"query"}
def codelike(k,v):
    if k=="sql": return bool(re.match(r"\s*(?:select|with|insert|update|delete|create|alter|drop)\s",v,re.I))
    return len(re.findall(r"[{}();<>=`$|\[\]]",v))>=(4 if k!="shell" else 6)
code=[(CODE[r["source"]],r["value"]) for r in T if not r["label"] and r["source"] in CODE and 12<=len(r["value"])<=2000 and codelike(CODE[r["source"]],r["value"])]
bysort=collections.defaultdict(list); [bysort[k].append(v) for k,v in dict.fromkeys(code)]; [R.shuffle(v) for v in bysort.values()]
richc=[c for c in cand if RICH.search(c["name"])]; idc=[c for c in cand if not RICH.search(c["name"]) and re.fullmatch(r"-?[\d.]{1,20}|[\w.:-]{1,40}",c["value"])]; R.shuffle(idc)
sorts=sorted(bysort); take=[]; at=collections.Counter(); want=len(richc)*3*(3 if SPLIT=="train" else 2)
while len(take)<want:
    k=R.choice(sorts)
    if at[k]>=len(bysort[k]): sorts.remove(k); continue
    take.append((k,bysort[k][at[k]])); at[k]+=1
rows2=[]; short=lambda c:[v for _g,v in R.sample(bykind[kind(c["value"])],8)]
def add(ci,c,v,l,how,m=0,sort="-"): rows2.append({"c":f"{how[:1]}{ci}",**{k:c[k] for k in("method","path","ctype","slot","name","sib")},"value":v,"label":l,"lang_mask":m,"how":how,"sort":sort,"rich":bool(RICH.search(c["name"])),"source":c["source"]})
def attack(): a=R.choice(att[R.choices(fam,wf)[0]]); return a["value"],a["lang_mask"]
for i in range(0,len(take)-2,3):
    c=richc[(i//3)%len(richc)]; [add(i,c,v,0,"belongs",sort=k) for k,v in take[i:i+3]]; add(i,c,c["value"],0,"belongs-own"); add(i,c,short(c)[0],0,"belongs-other")
    for _ in range(3): v,m=attack(); add(i,c,v,1,"belongs-attack",m)
for i in range(0,len(take)-1,2):
    c=idc[(i//2)%len(idc)]; [add(i,c,v,.5,"misplaced",sort=k) for k,v in take[i:i+2]]; v,m=attack(); add(i,c,v,1,"misplaced-attack",m)
    for v in [c["value"],*short(c)[:4]]: add(i,c,v,0,"misplaced-other")
json.dump(rows2,open(OUT/f"{SPLIT}2.json","w"),ensure_ascii=False); print("type 2 rows",len(rows2),"rich contexts",len(richc),"id contexts",len(idc),"contents",dict(at),collections.Counter((r["how"],r["label"]) for r in rows2))
for r in R.sample([r for r in rows2 if r["how"] in("belongs","misplaced")],10): print("  ",r["label"],"|",r["path"][:45],"|",r["name"][:40],"|",ascii(r["value"][:80]))
