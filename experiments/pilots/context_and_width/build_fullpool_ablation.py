"""Full-pool ablation against the frozen, three-seed 512+structure pilot."""
import collections
import hashlib
import json
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from build_context_width_splits import W, read, views, key, usable, primary
from train_context_student import store,fit,_score_store


BASE=W.parent/"v7/ml_v34"
OUT=W/"fullpool"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prep():
    ds=W.parent.parent/"wafi-datasets"
    sys.path.extend([str(ds/"src"),str(ds/".venv/lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages")])
    from extract_v34_gateway_fields import context
    OUT.mkdir(exist_ok=True)
    original=json.loads((W/"provenance.json").read_text())
    for f in ("fit.parquet","score.parquet","requests.parquet","train_records.parquet","val_records.parquet","train_examples.parquet","val_all.parquet"):
        assert sha(W/f)==original["stage_sha256"][f]
    for f in ("prepare.py","student.py","extract.py"):
        assert sha(W/f)==original["code_sha256"][f]
    tr,va=read("train_records"),read("val_records")
    for col in ("uid","group"):
        assert not {r[col] for r in tr}&{r[col] for r in va}
    held={key(v) for r in read("val_all") for v in (r["text"],*views(r))}
    examples=read("train_examples")
    random.Random(317).shuffle(examples)
    result=[]
    seen=set()
    report={}
    for task in ("natural","expanded"):
        if task=="expanded":
            examples=[]
            for file in sorted(BASE.glob("train-*.parquet")):
                assert sha(file)==original["input_sha256"]["ml_v34/"+file.name]
                cols=["record_id","source","value","param_key","surface","is_augmented","label","lang_mask","langs"]
                for r in pq.read_table(file,columns=cols).to_pylist():
                    if not r["is_augmented"] and r["source"] not in ("format_twin","clean_address"):
                        continue
                    c=context(r["surface"],r["param_key"],r["value"])
                    examples.append(dict(text=r["value"],slot=r["surface"],label=r["label"],context=c,
                                         owner=-1,langs=r["langs"],mask=r["lang_mask"],source=r["source"]))
            random.Random(317).shuffle(examples)
            assert len(examples)==56136+12884
        skipped=collections.Counter()
        for r in examples:
            if not usable(r):
                skipped["short"]+=1
                continue
            vs=views(r)
            keys={key(v) for v in (r["text"],*vs)}-{""}
            if not keys or keys & held:
                skipped["normalised_overlap_or_empty"]+=1
                continue
            ident=key(vs[0])
            if ident in seen:
                skipped["duplicate"]+=1
                continue
            seen.add(ident)
            result.append(dict(views=vs,context=r["context"],slot=r["slot"],length=len(vs[0].encode()),owner=r["owner"],
                               label=r["label"],mask=r["mask"],family=primary(r),
                               source=tr[r["owner"]]["source"] if r["owner"]>=0 else r["source"]))
        if task=="natural":
            assert len(result)==221420,skipped
            assert {key(r["views"][0]) for r in read("fit")}<=seen
        assert not {key(v) for r in result for v in r["views"] if key(v)} & held
        assert not {"internet_noise","indonesia_web_logs","http_tarpit"}&{r["source"] for r in result}
        f=OUT/(task+".parquet")
        pq.write_table(pa.Table.from_pylist(result),f,compression="zstd")
        report[task]=dict(rows=len(result),positives=sum(t["label"] for t in result),added_pool=len(examples),
            dropped_from_added_pool=dict(skipped),sha256=sha(f),by_family=dict(collections.Counter(r["family"] for r in result if r["label"])),
            biggest=collections.Counter(r["source"] for r in result if r["label"]).most_common(3))
        print(task,report[task],flush=True)
    (OUT/"input.json").write_text(json.dumps(report,indent=2)+"\n")


def train(task):
    assert task in ("natural","expanded")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    path=OUT/(task+".parquet")
    assert sha(path)==json.loads((OUT/"input.json").read_text())[task]["sha256"]
    tr=pq.read_table(path,columns=["views","context","label","mask"]).to_pylist()
    val=read("score")
    active=np.array([x["active"] for x in val])
    y=torch.tensor([r["label"] for r in tr],dtype=torch.float32,device="cuda")
    masks=torch.tensor([r["mask"] for r in tr],device="cuda")
    langs=((masks[:,None]>>torch.arange(13,device="cuda"))&1).float()
    with ProcessPoolExecutor(5,mp_context=multiprocessing.get_context("spawn")) as pool:
        print(task,"preparing",len(tr),len(val),flush=True)
        data=store(tr,512,True,pool)
        scoring=store(val,512,True,pool)
    print(task,"bags",len(data.bag_len),"score bags",len(scoring.bag_len),flush=True)
    for seed in (1,2,3):
        m=fit(data,y,langs,seed,12)
        s=_score_store(m,scoring,batch=512)
        assert len(s)==len(val) and np.isfinite(s).all()
        save_file(m.state_dict(),str(OUT/f"{task}_{seed}.safetensors"))
        np.save(OUT/f"{task}_{seed}.npy",np.where(active,s,-np.inf))
        print(task,"saved",seed,flush=True)
        del m


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prep()
    else:
        train(sys.argv[1])
