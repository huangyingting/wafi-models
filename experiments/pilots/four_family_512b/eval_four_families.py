"""Only the val calibration groups set cutoffs. No exam and no test-time threshold selection."""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from build_512b_windows import OUT, SEEDS, read, sha

NAMES = ("student_raw","student_decode","student_type","student_local","cnn_local","transformer_local","teacher_local")
UNSEEN = ("internet_noise","indonesia_web_logs","http_tarpit")


def grouped(rows, column, sizes=None, lo=0):
    blocks = [[i for i in r[column] if sizes is None or sizes[i]>lo] for r in rows]
    idx = np.array([i for block in blocks for i in block],dtype=np.int64)
    owners = np.repeat(np.arange(len(rows)),[len(block) for block in blocks])
    def pool(x):
        out = np.full((len(x),len(rows)),-np.inf)
        for z,y in zip(x,out):
            np.maximum.at(y,owners,z[idx])
        return out
    return pool


def rate(hit, mask):
    n = int(mask.sum())
    counts = hit[:,mask].sum(1)
    return dict(n=n, counts=counts.tolist(),mean_pct=round(100*float(counts.mean())/n,4) if n else None)


def cutoff(z, budget):
    return np.sort(z,axis=1)[:,::-1][:,int(budget*z.shape[1]),None]


def roc_at_budget(scores, masks, budget):
    neg = scores[:,masks["benign"]]
    cut = cutoff(neg,budget)
    share = ((budget*neg.shape[1]-(neg>cut).sum(1))/(neg==cut).sum(1))[:,None]
    assert np.all((share>=0)&(share<=1))
    expected = (scores>cut)+share*(scores==cut)
    assert np.allclose(expected[:,masks["benign"]].mean(1),budget)
    out = {"boundary_fraction":share.ravel().tolist()}
    for key in ("attacks","benign","novel","new_source"):
        pct = 100*expected[:,masks[key]].mean(1)
        out[key] = dict(mean_pct=round(float(pct.mean()),4),per_seed=pct.round(4).tolist())
    return out


def eval_model(x, rows, sizes, pools, masks, budget):
    req, target, long512, long1024 = pools
    calibration = masks["calibration"]
    score = req(x[:,:,0])
    threshold = cutoff(score[:,calibration],budget)
    hit = score>threshold
    direct = target(x[:,:,0])>threshold
    assert np.all(~direct|hit) and np.all(hit[:,calibration].mean(1)<=budget)
    result = {k:rate(hit,v) for k,v in masks.items()}
    a,b = masks["attacks"],masks["benign"]
    result["cutoff"] = threshold[:,0].tolist()
    result["target_hits"] = rate(direct,a)
    result["only_other_field"] = rate(hit & ~direct,a)
    result["novel_direct"] = rate(direct,masks["novel"])
    result["unseen_direct"] = rate(direct,masks["new_source"])
    family = np.array([r["family"] for r in rows])
    result["by_family_direct"] = {k:rate(direct,a & (family==k)) for k in sorted(set(family[a]))}
    groups = np.array([r["group"] for r in rows],dtype=object)
    result["affected_benign_groups"] = [len(set(groups[b & h])) for h in hit]
    result["largest_benign_group_hits"] = [max(Counter(groups[b & h]).values(),default=0) for h in hit]
    result["total_benign_groups"] = len(set(groups[b]))
    lengths = np.array([r["raw_bytes"] for r in rows])
    for limit, pool in ((512,long512),(1024,long1024)):
        mask = a & (lengths>limit)
        full = pool(x[:,:,0])>threshold
        head = pool(x[:,:,1])>threshold
        assert np.all(~head|full)
        result[f"over_{limit}"] = dict(request_misses=rate(~hit,mask),
            long_target_misses=rate(~full,mask),first_window_misses=rate(~head,mask),
            recovered_by_sliding=rate(~head & full,mask),only_other_field=rate(hit & ~full,mask))
        selected = [i for r in rows if r["label"] for i in r["targets"] if sizes[i]>limit]
        result[f"over_{limit}"]["per_target_misses"] = rate(x[:,selected,0]<=threshold,np.ones(len(selected),bool))
    # Secondary ROC point diagnostic only: never use this cutoff in the reported held-out rates.
    result["retrospective_roc_interpolated"] = roc_at_budget(score,masks,budget)
    return result,(hit,direct)


def delta(a, b, idx, groups):
    """Paired, cluster-resampled deltas, with the calibration thresholds held fixed."""
    _,ix = np.unique(groups[idx],return_inverse=True)
    diff = (a.astype(float)-b.astype(float))[:,idx].mean(0)
    sums = np.bincount(ix,weights=diff)
    sizes = np.bincount(ix)
    n = len(sums)
    rng = np.random.default_rng(31415)
    samples = []
    for _ in range(20):
        picks = rng.integers(n,size=(50,n))
        samples.extend(100*sums[picks].sum(1)/sizes[picks].sum(1))
    return dict(mean_pp=round(float(diff.mean()*100),4),ci95_pp=np.percentile(samples,[2.5,97.5]).round(4).tolist())


def evaluate():
    design = json.loads((OUT/"design.json").read_text())
    assert all(sha(OUT/k)==h for k,h in design["input_sha256"].items())
    rows = read("requests")
    sizes = np.array([len(r["values"][0]) for r in read("score")])
    a = np.array([bool(r["label"]) for r in rows])
    cal = np.array([r["calibration"] for r in rows])
    assert not (a&cal).any()
    groups = np.array([r["group"] for r in rows],dtype=object)
    sources = np.array([r["source"] for r in rows])
    b = ~a & ~cal
    masks = dict(calibration=cal,attacks=a,benign=b,new_source=a & np.isin(sources,UNSEEN),
                 hard_benign=b & np.array([r["hard"] for r in rows]),novel=a & np.array([r["novel"] for r in rows]),
                 incomplete=a & np.array([r["incomplete"] for r in rows]),
                 **{s:a & (sources==s) for s in UNSEEN})
    pools = [grouped(rows,"fields"),grouped(rows,"targets"),grouped(rows,"targets",sizes,512),
             grouped(rows,"targets",sizes,1024)]
    result = dict(dataset_snapshot_id=design["dataset_snapshot_id"],design=design,
                  split="val", selection="threshold from benign calibration groups only; compare using strict >",
                  units="bytes before tokenizer, max over views/windows/fields; long targets exclude short co-targets",
                  export={k:json.loads((OUT/(k+".json")).read_text()) for k in ("train","val")},
                  conditions={}, paired={}, code_sha256={f:sha(OUT/f) for f in ("evaluate.py","run.py","net.py","cache.py")})
    result["roc_note"] = "Validation ranking only. Interpolate within a tied score to compare at the exact same observed FPR; not an operating threshold."
    result["parity"] = json.loads((OUT/"binary_parity.json").read_text())
    result["fusion_diagnostic"] = json.loads((OUT/"fusion.json").read_text())
    decisions = {}
    for name in NAMES:
        seeds = [s for s in SEEDS if (OUT/f"{name}_{s}.json").is_file()]
        if not seeds:
            continue
        checks = []
        for seed in seeds:
            doc = json.loads((OUT/f"{name}_{seed}.json").read_text())
            assert all(sha(OUT/p)==h for p,h in doc["artifacts"].items())
            assert doc["fields"]==design["train"]
            assert all(sha(OUT/p)==h for p,h in doc["recipe"].items() if not p.endswith(".npz"))
            checks.append(doc)
        x = np.stack([np.load(OUT/f"{name}_{s}.npy") for s in seeds])
        assert x.shape==(len(seeds),len(sizes),2) and not np.isnan(x).any()
        res = dict(seeds=seeds,checkpoints=checks)
        for budget in (.001,.005):
            metrics, flags = eval_model(x,rows,sizes,pools,masks,budget)
            res[str(budget)] = metrics
            decisions[name,budget] = flags
            print(name,seeds,budget, {k:metrics[k]["mean_pct"] for k in ("attacks","benign","new_source","novel")},
                  "long miss",*[metrics[f"over_{limit}"]["long_target_misses"]["mean_pct"] for limit in (512,1024)])
        if (OUT/(name+"_cpu.json")).exists():
            res["cpu"] = json.loads((OUT/(name+"_cpu.json")).read_text())
        result["conditions"][name] = res
    for name,res in result["conditions"].items():
        reference = "student_raw" if name.startswith("student") else "student_local"
        if name==reference or reference not in result["conditions"] or res["seeds"]!=result["conditions"][reference]["seeds"]:
            continue
        y,z = decisions[name,.005][0],decisions[reference,.005][0]
        result["paired"][name+" minus "+reference] = {k:delta(y,z,masks[k],groups) for k in ("benign","attacks","new_source","novel")}
    result["complete"] = all(result["conditions"].get(k,{}).get("seeds")==list(SEEDS) and
                             "cpu" in result["conditions"][k] for k in NAMES)
    tmp = OUT/"report.json.pending"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT/"report.json")


if __name__=="__main__":
    evaluate()
