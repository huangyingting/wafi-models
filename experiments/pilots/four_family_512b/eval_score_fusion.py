"""Validation diagnostic only. Compare a fixed blend to max without dropping decoded evidence."""
import json
import numpy as np
import torch
from safetensors.torch import load_model
from build_512b_windows import OUT, read, sha, SEEDS
from models_four_families import make
from eval_four_families import eval_model, grouped, UNSEEN, delta


@torch.inference_mode()
def components(seed):
    model = make("student").eval()
    load_model(model,str(OUT/f"student_local_{seed}.safetensors"))
    with np.load(OUT/"student_score.npz") as cache:
        lens, counts = cache["lengths"],cache["counts"]
        codes, raw, prefix = cache["codes"],cache["raw"],cache["prefix"]
        active = cache["active"]
        data = torch.from_numpy(cache["data"])
    pos = np.r_[0,lens.cumsum()]
    scores = []
    for i in range(0,len(lens),256):
        offsets = pos[i:i+257]-pos[i]
        args = data[pos[i]:pos[i]+offsets[-1]],torch.from_numpy(offsets),torch.from_numpy(codes[i:i+256])
        scores.append(model(*args)[:,0].numpy())
    scores = np.concatenate(scores)
    starts = counts.cumsum()-counts
    def pool(mask):
        x = np.column_stack([np.maximum.reduceat(np.where(keep,scores,-np.inf),starts) for keep in (mask,mask&prefix)])
        assert np.isfinite(x).all()
        return x
    top = pool(np.ones(len(scores),bool))
    parsed = pool(raw)
    top[~active] = -np.inf
    parsed[~active] = -np.inf
    expected = np.load(OUT/f"student_local_{seed}.npy")
    assert np.allclose(top,expected,atol=.001)
    return expected,parsed


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = read("requests")
    sizes = np.array([len(r["values"][0]) for r in read("score")])
    a = np.array([r["label"]==1 for r in rows])
    cal = np.array([r["calibration"] for r in rows])
    masks = dict(calibration=cal,attacks=a,benign=~a&~cal,novel=a & np.array([r["novel"] for r in rows]),
        new_source=a & np.array([r["source"] in UNSEEN for r in rows]))
    groups = np.array([r["group"] for r in rows],dtype=object)
    pools = [grouped(rows,"fields"),grouped(rows,"targets"),grouped(rows,"targets",sizes,512),
             grouped(rows,"targets",sizes,1024)]
    top,parsed = [np.stack(x) for x in zip(*(components(s) for s in SEEDS))]
    result = dict(dataset_snapshot_id=json.loads((OUT/"design.json").read_text())["dataset_snapshot_id"],
        code=sha(OUT/"fusion.py"),seeds=SEEDS,split="val",note="Post-hoc diagnostic only; never tuned on an exam. Each formula recalibrated independently.")
    for budget in (.001,.005):
        z = {}
        for label,x in (("max",top),("blend_75_max_25_parsed",.75*top+.25*parsed),("parsed_only",parsed)):
            metrics,(hit,direct) = eval_model(x,rows,sizes,pools,masks,budget)
            if label=="max":
                ref = hit
            else:
                metrics["paired_vs_max"] = {k:delta(hit,ref,masks[k],groups) for k in ("attacks","benign","new_source","novel")}
            z[label]=metrics
            print(budget,label,[metrics[k]["mean_pct"] for k in ("attacks","benign","new_source","novel")],
                  [metrics[f"over_{n}"]["long_target_misses"]["mean_pct"] for n in (512,1024)],flush=True)
        result[str(budget)]=z
    (OUT/"fusion.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
