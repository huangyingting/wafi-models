"""Train and compare 1024/512 against 512/256 on the identical uncapped inputs."""
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file

from build_fullpool_ablation import OUT, sha
from build_context_width_splits import W, read
from train_context_student import store, fit, _score_store
from eval_group_calibration import load, evaluate, masks, rate, partial, summary
from eval_diagnostics import causes


TARGET=W/"window1024"
NAMES=("fullpool/natural","window1024/natural")


def run(seed,task="natural"):
    assert seed in (1,2,3)
    assert task in ("natural","expanded")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.11)
    f=OUT/(task+".parquet")
    assert sha(f)==json.loads((OUT/"comparison.json").read_text())["train_inputs"][task]["sha256"]
    train=pq.read_table(f,columns=["views","context","label","mask"]).to_pylist()
    score=read("score")
    y=torch.tensor([x["label"] for x in train],dtype=torch.float32,device="cuda")
    bits=torch.tensor([x["mask"] for x in train],device="cuda")
    langs=((bits[:,None]>>torch.arange(13,device="cuda"))&1).float()
    print(seed,len(train),len(score),"fields",flush=True)
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context("spawn")) as pool:
        data=store(train,1024,True,pool)
        val=store(score,1024,True,pool)
    print(seed,len(data.bag_len),len(val.bag_len),"windows",flush=True)
    model=fit(data,y,langs,seed,12)
    pred=_score_store(model,val,batch=512)
    assert len(pred)==len(score) and np.isfinite(pred).all()
    save_file(model.state_dict(),str(TARGET/f"{task}_{seed}.safetensors"))
    np.save(TARGET/f"{task}_{seed}.npy",np.where([x["active"] for x in score],pred,-np.inf))
    print(seed,"saved",flush=True)


def compare():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import report_byte_models as report

    report.MODELS=NAMES
    requests,fields=read("requests"),read("score")
    m=masks(requests)
    sizes=np.array([x["length"] for x in requests])
    slices=dict(mid=(sizes>512)&(sizes<=1024),over=(sizes>1024),short=(sizes<=512))
    result={}
    arrays={}
    extra={}
    diag={}
    for name in NAMES:
        scores=load(name,fields)
        r,a,b=evaluate(requests,m,scores)
        result[name]=r
        arrays[name]=a,b
        diag[name]=causes(requests,fields,m,scores)
        extra[name]={}
        for q,d in r.items():
            t=np.array(d["cutoff_logits"])[:,None]
            extra[name][q]={k:dict(attacks=rate(a>t,mask&m["attacks"]),
                                    targets=rate(b>t,mask&m["attacks"]),
                                    fp=rate(a>t,mask&m["benign"])) for k,mask in slices.items()}
            print(name,q,"split recall",[(k,x["attacks"]["n"],x["attacks"]["pct"]) for k,x in extra[name][q].items()])
    previous=json.loads((OUT/"comparison.json").read_text())
    assert result[NAMES[0]]==previous["validation"][NAMES[0]]
    summary(result)
    curves={str(q):partial(arrays,m,q) for q in (.001,.005)}
    ci=report.intervals(requests,arrays,m)
    for q,x in curves.items():
        for k,y in x.items():
            print(q,k,"mean recall, unseen, >512B",y["attacks"]["pct"],y["new_source"]["pct"],y["very_long_attack"]["pct"])
    print("paired intervals",ci)
    meta=dict(dataset_snapshot_id=previous["snapshot_id"],seeds=[1,2,3],epochs=12,
              training_input_sha256=previous["train_inputs"]["natural"]["sha256"],
              width_stride_bytes={NAMES[0]:[512,256],NAMES[1]:[1024,512]},
              validation=result,length_slices=extra,low_fpr_curves=curves,paired_intervals=ci,
              fp_diagnostics=diag,script_sha256=sha(Path(__file__)),
              checkpoints={p.name:sha(p) for p in TARGET.iterdir() if p.suffix in (".safetensors",".npy")})
    (TARGET/"comparison.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="compare":
        compare()
    else:
        run(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "natural")
