"""Validate finished runs and reduce them to a portable aggregate-only width report."""
import json
import sys
from pathlib import Path
import numpy as np
from safetensors import safe_open
from eval_robustness import W, ROOT, NAMES, read, model_arrays, masks, group_max, sha, cutoff


def verify_checkpoint(trainer,code,seed):
    pool,width=code.split("_")
    path=(ROOT/f"teacher_{code}_{seed}.safetensors" if trainer=="teacher" else
          W/("fullpool" if width=="512" else "window1024")/f"{pool}_{seed}.safetensors")
    with safe_open(path,framework="pt",device="cpu") as f:
        count=sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
    assert count==(70835727 if trainer=="teacher" else 4209838)
    return sha(path)


def report(students_only):
    raw=json.loads((ROOT/("students.json" if students_only else "matrix.json")).read_text())
    prior=json.loads((ROOT/"students.json").read_text())
    trainers=["student"] if students_only else ["student","teacher"]
    assert raw["seeds"]==[1,2,3] and len(raw["conditions"])==4*len(trainers)
    assert all(raw["conditions"][k]==v for k,v in prior["conditions"].items())
    assert all(sha(W/k)==v for k,v in raw["inputs"].items())
    rec=read("requests")
    fields=read("score")
    pairs=read("width/pairs")
    assert len(pairs)==2*raw["paired_validation"]["paired"]
    m=masks(rec)
    assert not set(r["group"] for r in rec if r["calibration"]) & set(r["group"] for r in rec if not r["calibration"])
    result=dict(dataset_snapshot_id=raw["dataset_snapshot_id"],seeds=raw["seeds"],inputs=raw["inputs"],
                study="Validation only. Percent metrics; paired counts pooled across three seeds, not independent observations.",
                windows="Student bytes, stride half width; Teacher tokens including context, 64 token overlap. Local unfiltered training snapshots.",
                pairs=raw["paired_validation"],student_cpu_us_p50_p90=raw["cpu_student_microseconds"],
                changes=raw["changes"],conditions={},weights_sha256={},folds={},
                intervals_pct_points=raw["intervals"])
    result["pairs"]["strictly_longer"]=sum(b["length"]>a["length"] for a,b in zip(pairs[::2],pairs[1::2]))
    result["sample_sizes"]={k:int(np.sum(m[k])) for k in ("calibration","attacks","benign","new_source","novel","long_attack","very_long_attack")}
    result["fold_means_order"]=["all attacks","unseen sources","longer than 512 bytes"]
    for model in trainers:
        folds=json.loads((ROOT/f"folds_{model}.json").read_text())
        assert len(folds["models"])==4 and sum(folds["fold_sizes"])==folds["eligible_requests"]==20200
        assert folds["groups"]==7046 and folds["budget"]==.005
        result["folds"][model]=folds
        for code in NAMES:
            name=model+"_"+code
            result["weights_sha256"][name]=[verify_checkpoint(model,code,seed) for seed in raw["seeds"]]
            base=raw["conditions"][name]
            scores,paired=model_arrays(model,code,raw["seeds"],fields)
            assert paired.shape==(3,len(pairs))
            req=group_max(scores,rec,"fields")
            out={"false_positive_causes":base["fp"],"calibration_variants":{}}
            for q in ("0.001","0.005"):
                z=base["individual"][q]
                t=np.array([cutoff(s[m["calibration"]],float(q)) for s in req])[:,None]
                assert np.array_equal(t[:,0],z["thresholds"])
                flagged=req>t
                assert (flagged[:,m["calibration"]].mean(axis=1)<=float(q)).all()
                for k in ("attacks","benign","new_source","novel","very_long_attack","natural_benign"):
                    assert flagged[:,m[k]].sum(axis=1).tolist()==z[k]["counts"]
                original=paired[:,::2]>t
                changed=paired[:,1::2]>t
                assert (original & ~changed).sum(axis=1).tolist()==z["pairs"]["all"]["lost"]
                assert original.sum(axis=1).tolist()==z["pairs"]["all"]["original_hits"]
                out[q]={k:z[k] for k in ("attacks","benign","new_source","novel","long_attack","very_long_attack","direct","long_direct","pairs")}
                out[q]["unseen_by_source"]={k:v["pct"] for k,v in z["per_source"].items()}
                out[q]["family_direct_pct"]={k:v["pct"] for k,v in base["validation"][q]["target_by_family"].items()}
                out[q]["low_fpr_curve_pct"]={k:v["pct"] for k,v in raw["curves"][q][name].items()}
                for policy in ("group_guard","median"):
                    out["calibration_variants"].setdefault(policy,{})[q]={k:base[policy][q][k]["pct"] for k in ("attacks","benign","new_source","very_long_attack")}
            result["conditions"][name]=out
            print(name, "checked",len(result["weights_sha256"][name]), "seeds",flush=True)
    out=ROOT/("student_validated.json" if students_only else "validated.json")
    tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+"\n")
    tmp.replace(out)
    print("verified",out.name,sha(out),flush=True)


if __name__=="__main__":
    report("--student" in sys.argv)
