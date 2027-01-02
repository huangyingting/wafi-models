"""CPU forwarding only, on the same fields and single-thread protocol as the pilot."""
import random
import json
from time import perf_counter_ns
import numpy as np
import torch
from safetensors.torch import load_model
from build_context_width_splits import read,W
from train_context_student import bags,WafiAttackStudent


@torch.inference_mode()
def measure(rows, width):
    folder=W/("fullpool" if width==512 else "window1024")
    net=WafiAttackStudent().eval()
    load_model(net,str(folder/"natural_1.safetensors"))
    expected=np.load(folder/"natural_1.npy")
    batch=[]
    samples={}
    errors=[]
    for i,k,row in rows:
        flat,lens,_=bags(([row],width,True))
        offsets=np.cumsum(lens)-lens
        batch.append((k,torch.from_numpy(flat),torch.from_numpy(offsets)))
        scores=net(*batch[-1][1:])[:,0].max()
        errors.append(abs(scores.item()-expected[i]))
        samples.setdefault(k,[])
    assert max(errors)<.025
    for _ in range(3):
        for k,idx,off in batch:
            start=perf_counter_ns()
            net(idx,off)[:,0].max()
            samples[k].append((perf_counter_ns()-start)/1000)
    return {k:np.percentile(x,[50,90]).round(2).tolist() for k,x in samples.items()}


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng=random.Random(775)
    fields=read("score")
    samples=[]
    for lo,hi in ((4,128),(129,512),(513,1024),(1025,2048),(2049,65536)):
        ids=[i for i,r in enumerate(fields) if r["active"] and lo<=r["length"]<=hi]
        samples.extend((i,f"{lo}-{hi}",fields[i]) for i in rng.sample(ids,min(128,len(ids))))
    rng.shuffle(samples)
    timings={str(w):measure(samples,w) for w in (512,1024)}
    print(timings)
    (W/"window1024/cpu.json").write_text(json.dumps(timings,indent=2)+"\n")
