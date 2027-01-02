"""One CPU thread, warm PyTorch FP32, original windows, no preprocessing or batching across fields."""
from collections import defaultdict
from time import perf_counter_ns
import random
import sys
import json
import numpy as np
import torch
from safetensors.torch import load_model
from byte_sequence_models import ByteModel, HERE, windows, SPEC
from build_context_width_splits import W, read
from wafi_models.waf_attack.features import hash_ngrams
from wafi_models.waf_attack.student_ngram_mlp import WafiAttackStudent


def get_model(name):
    if name == "teacher512":
        from transformers import AutoModelForSequenceClassification,AutoConfig
        from wafi_models.waf_attack.teacher_deberta import MultiTaskDebertaTeacher
        from tokenize_deberta_windows import BASE
        c=AutoConfig.from_pretrained(BASE,local_files_only=True,num_labels=2)
        m=MultiTaskDebertaTeacher(AutoModelForSequenceClassification.from_config(c),c.hidden_size)
    elif name=="s512_local":
        m=WafiAttackStudent()
    else:
        m=ByteModel(name)
    root=HERE if name in ("cnn","transformer") else W
    load_model(m,str(root/f"{name}_1.safetensors"),strict=True)
    return m.eval()


def padded(rows):
    sizes=torch.tensor(list(map(len,rows)))
    ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.long) for x in rows],batch_first=True)
    return ids,sizes


def inputs(name,r,tokens):
    if name=="teacher512":
        ids,_=padded(tokens)
        return ids,ids.ne(0).long()
    if name=="s512_local":
        bags=[hash_ngrams(w,SPEC) for w in windows(r)]
        return torch.from_numpy(np.concatenate(bags)),torch.tensor(np.cumsum([0]+list(map(len,bags[:-1]))))
    return padded([[b+1 for b in w] for w in windows(r)])


@torch.inference_mode()
def benchmark(name, data):
    m=get_model(name)
    batches=[(label,inputs(name,r,tokens)) for label,r,tokens in data]
    def score(x):
        z=m(*x)
        return (z[0][:,1]-z[0][:,0]).max() if name=="teacher512" else z[:,0].max()
    for _,x in batches[:25]:
        assert torch.isfinite(score(x))
    times=defaultdict(list)
    for _ in range(3):
        for label,x in batches:
            start=perf_counter_ns()
            score(x)
            times[label].append((perf_counter_ns()-start)/1000)
    return {"parameters":sum(p.numel() for p in m.parameters()),
            "cpu_us_p50_p90":{k:np.round(np.percentile(t,[50,90]),1).tolist() for k,t in times.items()}}


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng=random.Random(775)
    rows=read("score")
    chosen=[]
    for lo,hi in ((4,128),(129,512),(513,2048)):
        ids=[i for i,r in enumerate(rows) if r["active"] and lo<=r["length"]<=hi]
        chosen.extend((f"{lo}-{hi}",i) for i in rng.sample(ids,128))
    rng.shuffle(chosen)
    tokenized={i:[] for _,i in chosen}
    if "teacher512" in sys.argv:
        for t in read("score_tokens"):
            if t["owner"] in tokenized:
                tokenized[t["owner"]].append(t["ids"])
    data=[(k,rows[i],tokenized[i]) for k,i in chosen]
    for name in sys.argv[1:]:
        res=benchmark(name,data)
        print(name,res,flush=True)
        (HERE/f"cpu_{name}.json").write_text(json.dumps(res,indent=2)+"\n")
