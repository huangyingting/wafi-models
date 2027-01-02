"""Unpooled byte tokens, disjoint structural tokens, one owner per request."""
import os
import hashlib,json,pickle
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
P = WORK / "shellfull"
OLD = WORK / "shellpilot"
W=1024
STRIDE=896


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(v):
    return b" ".join(v.lower().split())


def flatten(row,vocab,fit=False):
    def token(s):
        if fit:vocab.setdefault(s,len(vocab)+258)
        return vocab.get(s,256)
    def tag(s):
        return np.array([token(s)],np.int16)
    def raw(v):
        return np.frombuffer(v,np.uint8).astype(np.int16)
    fields=row["items"]
    parts=[np.r_[tag("method"),raw(fields[0]["context"][0].encode())]]
    hosts=[np.zeros(len(parts[0]),bool)]
    for f in fields:
        _,src,role,kind,path,rep=f["context"]
        meta=[token("src:"+src),token("role:"+role),token("type:"+kind)]
        if path:meta.extend(token("step:"+s) for s in path.split("."))
        if rep:meta.append(token("position:"+rep))
        prefix=np.array([*meta,token("key")],np.int16)
        data=np.concatenate([prefix,raw(f["key"]),tag("value"),raw(f["v"]),tag("end")])
        mask=np.zeros(len(data),bool)
        if src=="header" and f["key"].lower()==b"host" and f["v"]:
            mask[-1-len(f["v"]):-1]=True
        hosts.append(mask)
        parts.append(data)
    return np.concatenate(parts),np.array(list(map(len,parts))),np.concatenate(hosts)


def pack(row,vocab,fit=False):
    tokens,n,host=flatten(row,vocab,fit)
    starts=np.r_[0,n.cumsum()]
    slices=list(range(0,max(0,len(tokens)-W),STRIDE))+[max(0,len(tokens)-W)]
    assert slices[0]==0 and slices[-1]+W>=len(tokens)
    for start in slices:
        end=min(start+W,len(tokens))
        low=starts.searchsorted(start,side="right")
        high=starts.searchsorted(end)
        sizes=np.diff(np.r_[start,starts[low:high],end])
        assert min(sizes)>0 and sizes.sum()==end-start
        yield tokens[start:end],sizes,host[start:end]


def run():
    with (OLD/"local_rows.bin").open("rb") as f:prior,values,_=pickle.load(f)
    tr,va=[pq.read_table(OLD/f"{sp}.parquet").to_pylist() for sp in ("train","val")]
    valall={norm(f["v"]) for r in va for f in r["items"]}-{b""}
    valpos={norm(f["v"]) for r in va for f in r["items"] if f["marked"]}-{b""}
    tr=[r for r in tr if not any(norm(f["v"]) in (valall if f["marked"] else valpos) for f in r["items"])]
    assert len(tr)==14490 and len(va)==21749
    assert not {r["group"] for r in tr}&{r["group"] for r in va}
    vocab={}
    info={}
    for split,rows,ref in (("train",tr,prior[:len(tr)]),("val",va,prior[len(tr):])):
        keys={(r["uid"],r["index"]):r["key"] for r in pq.read_table(P/f"{split}_keys.parquet").to_pylist()}
        blocks=[];fields=[];windows=[];n=[];host=[];sizes=[];masked_targets=[]
        for r,old in zip(rows,ref,strict=True):
            assert all(r[k]==old[k] for k in ("label","group","cal","source"))
            marked=False
            for i,(f,orig) in enumerate(zip(r["items"],old["fields"],strict=True)):
                assert f["v"]==values[orig[0]] and f["key"]==orig[1] and f["marked"]==orig[3]
                f["key"]=keys.get((r["uid"],i),f["key"])
                marked|=f["marked"] and f["context"][1]=="header" and f["key"]==b"host"
            masked_targets.append(marked)
            seq=list(pack(r,vocab,split=="train"))
            sizes.append(len(flatten(r,vocab)[0]))
            n.append(len(seq))
            for data,seg,h in seq:
                blocks.append(data);fields.append(seg);windows.append(len(data));host.append(h)
        path=P/(split+".npz")
        np.savez(path,x=np.concatenate(blocks),seg=np.concatenate(fields).astype(np.int32),c=np.array(list(map(len,fields))),
                 w=np.array(windows),n=np.array(n),host=np.concatenate(host),y=np.array([r["label"] for r in rows],np.float32),
                 sizes=np.asarray(sizes),masked_targets=masked_targets)
        info[split]=dict(n=len(rows),positive=sum(r["label"] for r in rows),complete=int(sum(s<=W for s in sizes)),
             sizes=np.percentile(sizes,[50,95,100]).tolist(),windows=len(blocks),tokens=sum(windows),host_targets=sum(masked_targets),
             max_windows=max(n),hash=sha(path))
        print(split,info[split],flush=True)
    (P/"vocab.json").write_text(json.dumps(vocab,indent=2))
    (P/"design.json").write_text(json.dumps(dict(info=info,width=W,stride=STRIDE,seed=71,
          origin=sha(OLD/"local_rows.bin"),schema="method, field source/role/kind/path/order, full key and parsed value, end; gateway selector order"),indent=2))


if __name__=="__main__":run()
