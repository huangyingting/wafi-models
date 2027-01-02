"""Consolidate all saved scores, detector-retention and field-level readouts. Validation only."""
import itertools
import json
import sys
import numpy as np
from eval_robustness import ROOT,W,NAMES,read,masks,model_arrays,group_max,analyze,show,sha
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_byte_models as report



def complete(models):
    seeds=[1,2,3]
    rec,fields=read("requests"),read("score")
    families=masks(rec)
    out=analyze(models,seeds)
    show(out)
    raw={}
    for model,code in itertools.product(models,NAMES):
        scores,pairs=model_arrays(model,code,seeds,fields)
        raw[f"{model}_{code}"]=(group_max(scores,rec,"fields"),group_max(scores,rec,"targets"))
    report.MODELS=list(raw)
    out["intervals"]=report.intervals(rec,raw,families)
    selected={}
    for name,(s,t) in raw.items():
        q=out["conditions"][name]["individual"]["0.005"]
        hit=s>np.array(q["thresholds"])[:,None]
        subset={}
        for group,rows in itertools.groupby(sorted((i for i,x in enumerate(rec) if families["benign"][i]),key=lambda i:rec[i]["group"]),key=lambda i:rec[i]["group"]):
            ids=list(rows)
            subset[group]=[len(ids),*hit[:,ids].sum(axis=1).tolist()]
        x=np.asarray(list(subset.values()))
        large=x[x[:,0]>=20]
        selected[name]=dict(groups=int(len(x)),affected=(x[:,1:]>0).sum(axis=0).tolist(),
                            largest_hits=x[:,1:].max(axis=0).tolist(),groups_with_20=int(len(large)),
                            large_group_fpr_pct=np.round(100*np.quantile(large[:,1:]/large[:,0,None],[.5,.95,.99,1.0],axis=0),3).tolist())
    out["group_fpr"]=selected
    out["cpu_student_microseconds"]=json.loads((W/"window1024/cpu.json").read_text())
    out["inputs"]={k:sha(W/k) for k in ("fullpool/natural.parquet","fullpool/expanded.parquet","score.parquet","requests.parquet","width/pairs.parquet")}
    out["code"]={k:sha(W/k) for k in ("measure.py","student.py","teacher_matrix.py","width_data.py","window_trial.py","width_compare.py","robustness.py","pair_score.py","window_cpu.py","arch/report.py")}
    out["labels"]="All examples pre-existing. Paired losses are conditional on detection of the unmodified short version, not a live bypass test."
    name="matrix" if len(models)==2 else "students"
    filename=ROOT/(name+".json")
    filename.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k,c in out["intervals"].items():
        print(k,"low-fpr",c["curve_0_to_0.005"],"new",c["new_source_0.005"])
    return filename


if __name__=="__main__":
    print(complete(sys.argv[1:]))
