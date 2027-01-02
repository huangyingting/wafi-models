"""Fixed-model ablation for selection vs the real pool vs pre-generated augmentation."""
import sys
import json
from pathlib import Path
import numpy as np
from build_context_width_splits import W,read
from eval_group_calibration import masks,load,summary,evaluate,partial
from eval_diagnostics import causes
from build_fullpool_ablation import sha,OUT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_byte_models as report



def main(preview):
    variants=("s512_local","fullpool/natural","fullpool/expanded")
    report.MODELS=variants
    meta=json.loads((W/"provenance.json").read_text())
    for f in ("score.parquet","requests.parquet","fit.parquet"):
        assert meta["stage_sha256"][f]==sha(W/f)
    rec,fields=read("requests"),read("score")
    m=masks(rec)
    result,arrays,fp={}, {}, {}
    common=[s for s in (1,2,3) if all((W/f"{n}_{s}.npy").exists() for n in variants)]
    print("Common seeds:",common,flush=True)
    if not common:return
    for name in variants:
        scores=np.stack([np.load(W/f"{name}_{s}.npy") for s in common]) if preview else load(name,fields)
        d,req,tgt=evaluate(rec,m,scores)
        result[name]=d
        arrays[name]=(req,tgt)
        fp[name]=causes(rec,fields,m,scores)
        print(name,"FP concentration",[(x["count"],x["distinct"],x["biggest"]) for x in fp[name]])
    summary(result)
    curves={str(q):partial(arrays,m,q) for q in (.001,.005)}
    for budget in curves:
        print(budget,"0 to budget mean recall, all / novel / unseen / >512B")
        for k,v in curves[budget].items():
            print(k,*(v[field]["pct"] for field in ("attacks","novel","new_source","very_long_attack")))
    if preview:return
    assert len(common)==3
    base=json.loads((W/"performance.json").read_text())["s512_local"]
    assert base==result["s512_local"]
    ci=report.intervals(rec,arrays,m)
    for k,v in ci.items():
        print(k,"0-.5 curve",v["curve_0_to_0.005"],"new@.1",v["new_source_0.001"],"new@.5",v["new_source_0.005"])
    output=dict(snapshot_id=meta["dataset_snapshot_id"],seeds=common,epochs=12,
                variants=variants,train_inputs=json.loads((OUT/"input.json").read_text()),
                validation=result,low_fpr_curves=curves,fp_diagnostics=fp,paired_intervals=ci,
                parent_manifest=sha(W/"provenance.json"),
                scripts={p.name:sha(p) for p in [W/"fullpool.py",W/"full_report.py",W/"arch/report.py"]},
                checkpoints={p.name:sha(p) for p in OUT.iterdir() if p.suffix in (".safetensors",".npy")})
    (OUT/"comparison.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--preview" in sys.argv)
