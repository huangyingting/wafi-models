"""Freeze the existing seed-71 Shell cascade before any external scoring."""
import os
import hashlib,json,pickle
from pathlib import Path
import numpy as np

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
P = WORK / "shellcascade"
M = WORK / "shellablate"
DATA = WORK / "shellpilot"
BIN = WORK / "input512/classifier_fields"
DS = Path(os.environ.get("WAFI_DATASETS", "/data/wafi-datasets"))
TEST = WORK / "testdata"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def build():
    report=json.loads((M/"report.json").read_text())
    for k,v in report["inputs"].items():assert sha(DATA/k)==v
    for k,v in report["code"].items():assert sha(M/k)==v
    checks={}
    for name in ("student","shift"):
        for suffix in (".safetensors","_head.safetensors"):
            f=name+suffix
            checks[f]=sha(M/f)
            assert checks[f]==report["artifacts"][f]
        f=name+"_pool.npy"
        checks[f]=sha(M/f)
        assert checks[f]==report["results"][name]["pool"]["sha256"]
    with (DATA/"local_rows.bin").open("rb") as f:rows,_,tags=pickle.load(f)
    va=[r for r in rows if not r["train"]]
    s,t=[np.load(M/f"{n}_pool.npy") for n in ("student","shift")]
    cal=np.array([r["cal"] for r in va])
    assert len(s)==len(t)==len(va)==21749 and cal.sum()==7083
    assert not any(r["label"] and r["cal"] for r in va)
    def cut(z,q):
        return float(np.sort(z[cal])[::-1][int(q*cal.sum())])
    first=cut(s,.05)
    routed=s>first
    rule={}
    for budget in (.005,.001):
        right=cut(np.where(routed,t,-np.inf),budget)
        final=routed&(t>right)
        assert final[cal].mean()<=budget
        rule[str(budget)]=dict(shift_gate=right,student_direct=cut(s,budget),shift_direct=cut(t,budget),cal_hits=int(final[cal].sum()))
    lock=dict(snapshot=report["dataset_snapshot_id"],seed=71,gate=first,gate_fraction=.05,calibration=7083,
              cal_forwarded=int(routed[cal].sum()),cutoffs=rule,comparison="strict >",tags=tags,
              weights=checks,local_rows=report["inputs"]["local_rows.bin"],exporter=sha(BIN),
              suites=["blazehttp_white","csic_normal","httpparams_normal","httpparams_shell_if_labeled","temporal_shell_only"],
              timing_seed=775,policy="No training, no tuning. Count false positives and routing on each external suite separately; exclude all other attack categories.")
    assert lock["exporter"]==json.loads((P.parent/"input512/design.json").read_text())["input_sha256"]["classifier_fields"]
    return lock


if __name__=="__main__":
    lock=build()
    path=P/"lock.json"
    if path.exists():assert json.loads(path.read_text())==lock
    else:path.write_text(json.dumps(lock,indent=2,allow_nan=False))
    print("frozen",sha(path),lock["cal_forwarded"],lock["gate"],lock["cutoffs"])
