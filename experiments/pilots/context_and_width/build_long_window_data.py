"""Frozen validation pairs and length-bucketed token inputs for the long-window experiment."""
from collections import defaultdict,Counter
import hashlib
import json
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from build_context_width_splits import W, read, views, key, local, usable, features
from build_fullpool_ablation import OUT,sha

TRIAL=W/"width"


def pairs():
    ds=W.parent.parent/"wafi-datasets"
    sys.path.extend([str(ds/"src"),str(ds/".venv/lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages")])
    from extract_v34_gateway_fields import context
    frozen=W.parent/"v8ctx/val.json"
    records=json.loads(frozen.read_text())["rows"]
    own={r["c"]:r["value"] for r in records if r["how"]=="own"}
    old=defaultdict(set)
    for r in read("val_examples"):
        if r["label"]:
            old[r["text"]].add(r["owner"])
    train={key(v) for x in pq.read_table(OUT/"expanded.parquet",columns=["views"]).column(0).to_pylist() for v in x}
    samples=[]
    skipped=Counter()
    for r in records:
        if r["how"]!="append":
            continue
        full=r["value"]
        prefix=own[r["c"]]
        assert full.startswith(prefix)
        suffix=full[len(prefix):]
        known=[v for v in (suffix,suffix.removeprefix(" ")) if v in old]
        if not known or len(set(known))!=1:
            skipped["unmatched_or_ambiguous"]+=1
            continue
        plain=known[0]
        group=[]
        for text in (plain,full):
            item={"slot":r["slot"],"text":text,"context":context(r["slot"],r["name"],text)}
            if not usable(item) or any(key(v) in train for v in views(item)):
                break
            group.append(features(item))
        if len(group)!=2:
            skipped["short_or_overlap"]+=1
            continue
        for x in group:
            x["pair_id"]=len(samples)//2
            x["input_group"]=r["c"]
        samples.extend(group)
    assert samples
    pq.write_table(pa.Table.from_pylist(samples),TRIAL/"pairs.parquet",compression="zstd")
    metadata=dict(input_sha256=sha(frozen),paired=len(samples)//2,skipped=skipped,
                  over512=sum(r["length"]>512 for r in samples[1::2]),
                  over1024=sum(r["length"]>1024 for r in samples[1::2]))
    (TRIAL/"pairs.json").write_text(json.dumps(metadata,indent=2))
    print(metadata,flush=True)


def tokenize():
    from tokenize_deberta_windows import BASE
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    assert tok.pad_token_id==0
    def ids(values):
        return tok(values,add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
    for name in ("pairs","score","natural","expanded"):
        path=TRIAL/"pairs.parquet" if name=="pairs" else W/"score.parquet" if name=="score" else OUT/(name+".parquet")
        rows=pq.read_table(path,columns=["views","context"]).to_pylist()
        buffers={w:[] for w in (512,1024)}
        for i in range(0,len(rows),512):
            batch=[(idx,v,local(r,v)) for idx,r in enumerate(rows[i:i+512],i) for v in r["views"]]
            text=ids([x[1] for x in batch])
            hints=ids([x[2] for x in batch])
            for (owner,_,_),v,d in zip(batch,text,hints,strict=True):
                head=[tok.cls_token_id,*d[:64],tok.sep_token_id]
                for width in buffers:
                    size=width-len(head)-1
                    start=0
                    while True:
                        buffers[width].append({"owner":owner,"ids":head+v[start:start+size]+[tok.sep_token_id]})
                        if start+size>=len(v):
                            break
                        start+=size-64
        for width,a in buffers.items():
            counts=np.bincount([x["owner"] for x in a])
            assert len(counts)==len(rows) and counts.min()>=1 and max(len(x["ids"]) for x in a)<=width
            if name=="score" and width==512:
                assert a==read("score_tokens")
            p=TRIAL/f"{name}{width}_tokens.parquet"
            pq.write_table(pa.Table.from_pylist(a),p,compression="zstd")
            print(name,width,len(rows),len(a),sum(len(x["ids"]) for x in a),int(counts.max()),flush=True)
        del buffers,a,rows


if __name__=="__main__":
    TRIAL.mkdir(exist_ok=True)
    pairs()
    tokenize()
