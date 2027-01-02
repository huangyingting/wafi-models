"""Single-worker replay and counterfactual audit of gate misses on positives only."""
import json,random
import numpy as np
from collections import defaultdict
from freeze_shell_cascade import P
import run_shell_cascade_inference as engine

from load_external_shell_suites import cases,normalize_http_bytes


def pct(x):
    return dict(n=len(x),ms_p50_p95_p99=np.percentile(x,[50,95,99]).round(4).tolist())


@engine.torch.inference_mode()
def verify():
    engine.setup()
    samples=[]
    rng=random.Random(engine.LOCK["timing_seed"])
    for k,n in (("blaze",33219),("csic",36000),("params",19304),("temporal",0)):
        keep=set(rng.sample(range(n),min(n,1000)))
        count=0
        for case in cases(k):
            if case[0].endswith("_shell"):samples.append(case)
            else:
                if count in keep:samples.append(case)
                count+=1
        assert count==n
    rng.shuffle(samples)
    assert len(samples)==3099
    measurements=defaultdict(list)
    audit=defaultdict(list)
    with engine.exporter() as p:
        for case in samples[:12]:engine.run(p,case)
        for case in samples:
            r=engine.run(p,case)
            assert r[1]=="ok"
            measurements[r[0]].append(r)
            if r[0].endswith("_shell"):
                rec=case[1] if isinstance(case[1],dict) else normalize_http_bytes(case[1])[0]
                fields,_=engine.export(p,rec)
                t=engine.classify("shift",engine.pack(fields))
                assert r[8] is None or abs(r[8]-t)<.0001
                for q,k in engine.LOCK["cutoffs"].items():
                    outcome=(r[7]>engine.LOCK["gate"],t>k["shift_gate"],t>k["shift_direct"])
                    audit[r[0],q].append(outcome)
                    if r[0]=="params_shell" and not r[5]:audit["params_unseen",q].append(outcome)
    summary={}
    for n,group in measurements.items():
        record=[tuple(x[:9]) for x in group]
        baseline={"temporal_shell":"temporal","params_normal":"params","params_shell":"params",
                  "csic_normal":"csic","blaze_white":"blaze"}[n]
        expected={tuple(json.loads(line)[:9]) for line in (P/f"{baseline}.jsonl").open()}
        assert all(item in expected for item in record)
        summary[n]=dict(total=pct([r[9] for r in group]),model=pct([r[10] for r in group]),
                        student=pct([r[11] for r in group]))
    for (n,q),items in audit.items():
        summary.setdefault(n,{})[q]=dict(n=len(items),shift_alone=sum(r[2] for r in items),
            gate_misses_that_shift_alone_catches=sum(not a and c for a,b,c in items),
            gate_misses_that_pass_conditional_cutoff=sum(not a and b for a,b,c in items))
    (P/"independent_cpu.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    for n,s in summary.items():print(n,s,flush=True)


if __name__=="__main__":verify()
