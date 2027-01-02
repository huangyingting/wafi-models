"""Fold stability on the completed Student trials. No change to primary scores or deployment policy."""
import json
import numpy as np
import torch
from build_512b_windows import OUT, read, sha, SEEDS
from eval_four_families import grouped, cutoff, UNSEEN
from eval_score_fusion import components


def cutoffs(x, inverse):
    budget = .005
    simple = cutoff(x,budget)
    n = inverse.max()+1
    rng = np.random.default_rng(411)
    resamples = [rng.multinomial(n,np.full(n,1/n),size=100).astype(np.int32) for _ in range(5)]
    guard = []
    for z,t in zip(x,simple[:,0],strict=True):
        order = np.argsort(-z)
        scores = []
        for draws in resamples:
            ranks = np.cumsum(draws[:,inverse[order]],1,dtype=np.int32)
            at = np.argmax(ranks>np.floor(budget*ranks[:,[-1]]),axis=1)
            scores.extend(z[order[at]])
        guard.append(max(t,np.quantile(scores,.9,method="higher")))
    return {"standard":simple,"conservative":np.asarray(guard)[:,None]}


def measure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = read("requests")
    lengths = np.array([len(r["values"][0]) for r in read("score")])
    attacks = np.array([r["label"]==1 for r in rows])
    unseen = np.array([r["source"] in UNSEEN for r in rows]) & attacks
    long = np.array([r["raw_bytes"]>512 for r in rows]) & attacks
    groups = np.array([r["group"] for r in rows],dtype=object)
    posgroups = set(groups[attacks])
    eligible = np.array([g not in posgroups for g in groups])
    names = np.unique(groups[eligible])
    assert eligible.sum()==20200 and len(names)==7046
    folds = [eligible & np.array([g in held for g in groups])
             for held in map(set,np.array_split(np.random.default_rng(669).permutation(names),5))]
    assert np.array_equal(np.sum(folds,axis=0),eligible)
    pool = grouped(rows,"fields")
    targets = grouped(rows,"targets",lengths,512)
    top,parsed = [np.stack(a)[:,:,0] for a in zip(*(components(s) for s in SEEDS))]
    variants = {"raw":np.stack([np.load(OUT/f"student_raw_{s}.npy")[:,0] for s in SEEDS]),
                "decode":np.stack([np.load(OUT/f"student_decode_{s}.npy")[:,0] for s in SEEDS]),
                "local":top, "local_blend":.75*top+.25*parsed}
    out = dict(dataset_snapshot_id=json.loads((OUT/"design.json").read_text())["dataset_snapshot_id"],
        split="val diagnostic only, same attacks in each fold; calibration negatives never scored in their own fold",
        code=sha(OUT/"calibration.py"),seeds=SEEDS,budget=.005,fold_seed=669,groups=len(names),benign=int(eligible.sum()),
        fold_sizes=[int(mask.sum()) for mask in folds],models={})
    for name,fields in variants.items():
        req,truth = pool(fields),targets(fields)
        metrics = {"standard":[],"conservative":[]}
        for held in folds:
            cal = eligible & ~held
            assert not set(groups[cal])&set(groups[held])
            _,inverse = np.unique(groups[cal],return_inverse=True)
            for policy,t in cutoffs(req[:,cal],inverse).items():
                metrics[policy].append(dict(fp=(req[:,held]>t).sum(1),tpr=(req[:,attacks]>t).mean(1),
                    unseen=(req[:,unseen]>t).mean(1),miss_long=(truth[:,long]<=t).mean(1)))
        result = {}
        for policy,ms in metrics.items():
            fp = np.stack([m["fp"] for m in ms])
            result[policy] = dict(oof_fpr_pct=round(float(100*fp.sum(0).mean()/eligible.sum()),4),
                fold_fpr_pct=np.round(100*fp.mean(1)/out["fold_sizes"],4).tolist(),
                **{k+"_pct":round(float(100*np.mean([m[k] for m in ms])),4) for k in ("tpr","unseen","miss_long")})
            print(name,policy,result[policy],flush=True)
        out["models"][name] = result
    (OUT/"folds.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    measure()
