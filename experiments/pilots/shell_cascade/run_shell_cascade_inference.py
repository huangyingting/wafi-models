"""Single-thread, single-request inference, with the second model called only after routing."""
import base64,json,pickle,sys,subprocess,time
from freeze_shell_cascade import P,M,DATA,BIN,sha,build
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shell_encoder_ablations"))
from bench_shell_ablation_cpu import encoder,request_net,load_model,parts,tensorize,reduce_max,torch,np
from load_external_shell_suites import strip_anon_tokens,normalize_http_bytes
import pyarrow.parquet as pq


def norm(b):
    return b" ".join(b.lower().split())


def setup():
    global LOCK,MODELS,TAGS,KNOWN,KNOWN_VALUES
    LOCK=json.loads((P/"lock.json").read_text())
    assert LOCK==build()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (DATA/"local_rows.bin").open("rb") as f:rows,values,tags=pickle.load(f)
    tr=[r for r in rows if r["train"]]
    KNOWN_VALUES={norm(value) for value in values}
    KNOWN=set()
    TAGS={}
    for split in ("train","val"):
        raw=pq.read_table(DATA/f"{split}.parquet",columns=["uid","items","group"]).to_pylist()
        KNOWN.update(r["uid"] for r in raw)
        if split=="val":
            aligned=[r for r in rows if not r["train"]]
            assert len(aligned)==len(raw)
            for old,new in zip(aligned,raw,strict=True):
                assert old["group"]==new["group"]
                for field,item in zip(old["fields"],new["items"],strict=True):
                    assert field[2]==[TAGS.get((i,t),0) for i,t in enumerate(item["context"])]
            continue
        # Same training-only tag insertion order as shellpilot/pilot.py, skipping purged requests.
        j=0
        for r in raw:
            if j==len(tr):break
            old=tr[j]
            if r["group"]!=old["group"] or len(r["items"])!=len(old["fields"]):continue
            if not all(values[f[0]]==it["v"] and f[1]==it["key"] for f,it in zip(old["fields"],r["items"])):continue
            for f,it in zip(old["fields"],r["items"]):
                for i,(t,code) in enumerate(zip(it["context"],f[2],strict=True)):
                    if t:
                        assert TAGS.setdefault((i,t),code)==code and code>0
            j+=1
        assert j==len(tr) and len(TAGS)==tags==LOCK["tags"]
    MODELS={}
    for name in ("student","shift"):
        net=encoder(name)
        head=request_net(tags,97 if name=="student" else 65).eval()
        load_model(head,str(M/f"{name}_head.safetensors"))
        MODELS[name]=net,head


def export(proc,rec):
    packet=dict(method=rec.get("method") or "GET",uri=rec.get("uri") or "/",headers=rec.get("headers") or [],
                http_version=rec.get("http_version") or "HTTP/1.1",body=rec.get("body") or "",body_b64=rec.get("body_b64"))
    proc.stdin.write(json.dumps(packet).encode("ascii")+b"\n")
    proc.stdin.flush()
    line=proc.stdout.readline()
    if not line:raise RuntimeError("exporter exited")
    reply=json.loads(line)
    if not reply:return [],True
    assert reply["version"]==2
    fields=[]
    for f in reply["fields"]:
        key=f["name"].lower() if f["slot"]=="header" else f["name"]
        key=strip_anon_tokens(key).encode("utf8")[-64:]
        val=base64.b64decode(f["bytes_b64"],validate=True).decode("utf8","surrogateescape")
        val=strip_anon_tokens(val).encode("utf8","surrogateescape")
        order=""
        if f["repeated"]:
            i,n=f["repeated"]
            order="first" if i==0 else "last" if i==n-1 else "middle"
        meta=[packet["method"],f["source"],f["role"],f["kind"],f["path"],order]
        fields.append((val,key,[TAGS.get((i,t),0) for i,t in enumerate(meta)]))
    return fields,reply["incomplete"]


def pack(fields):
    blocks=[list(parts(v)) for v,k,c in fields]
    flat=[v for block in blocks for v in block]
    order=np.argsort(list(map(len,flat)))
    batches=[]
    for start in range(0,len(order),32):
        ids=order[start:start+32]
        x=torch.from_numpy(tensorize([flat[j] for j in ids])).int()
        batches.append((ids,x))
    owners=torch.from_numpy(np.repeat(np.arange(len(blocks)),list(map(len,blocks))))
    keys=torch.from_numpy(tensorize([f[1] for f in fields])).int()[None]
    meta=torch.tensor([f[2] for f in fields])[None]
    return batches,owners,keys,meta,torch.ones((1,len(fields)),dtype=torch.bool)


def classify(name,packed):
    local,head=MODELS[name]
    batches,owners,keys,meta,ok=packed
    z=torch.empty((len(owners),97 if name=="student" else 65))
    for ids,x in batches:
        h,y,_=local(x)
        z[ids]=torch.cat([h[:,:64],y,h[:,64:]],1)
    rep=reduce_max(z,owners,ok.shape[1])
    return head(rep[None],keys,meta,ok).item()


def exporter():
    return subprocess.Popen([BIN,"--structured"],stdin=-1,stdout=-1)


@torch.inference_mode()
def run(proc,case):
    suite,raw,grade=case
    begin=time.perf_counter_ns()
    rec=raw if isinstance(raw,dict) else normalize_http_bytes(raw)[0]
    if not rec:return (suite,"parse")
    fields,incomplete=export(proc,rec)
    if not fields:return (suite,"empty")
    before=time.perf_counter_ns()
    packed=pack(fields)
    s=classify("student",packed)
    mid=time.perf_counter_ns()
    routed=s>LOCK["gate"]
    t=classify("shift",packed) if routed else None
    end=time.perf_counter_ns()
    assert np.isfinite(s) and (not routed or np.isfinite(t))
    seen=rec["raw_sha256"] in KNOWN
    seen_query=suite=="params_shell" and any(norm(v) in KNOWN_VALUES for v,k,c in fields if k==b"q" and v)
    long=max(len(f[0]) for f in fields)>512
    return (suite,"ok",grade,incomplete,seen,seen_query,long,s,t,(end-begin)/1e6,(end-before)/1e6,(mid-before)/1e6)


def verify():
    with (DATA/"local_rows.bin").open("rb") as f:rows,values,_=pickle.load(f)
    va=[r for r in rows if not r["train"]]
    s,t=[np.load(M/f"{k}_pool.npy") for k in ("student","shift")]
    rng=np.random.default_rng(775)
    sample=rng.choice(len(va),128,replace=False)
    diffs=[]
    with torch.inference_mode():
        for i in sample:
            x=pack([(values[j],key,meta) for j,key,meta,_ in va[i]["fields"]])
            diffs.append([abs(classify(k,x)-float(z[i])) for k,z in (("student",s),("shift",t))])
    assert np.max(diffs)<.01
    print("CPU vs reference",np.max(diffs,0),flush=True)


if __name__=="__main__":
    setup()
    verify()
