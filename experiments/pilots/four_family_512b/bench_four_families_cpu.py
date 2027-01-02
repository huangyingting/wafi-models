"""Single-thread field forward and full request replay including Rust subprocess and encoding."""
from collections import defaultdict
import json
import os
import random
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch
from safetensors.torch import load_model
from build_512b_windows import OUT, windows, read, eligible, local_views, sha
from models_four_families import BASE, make, encode

_DS = Path(os.environ.get("WAFI_DATASETS", "/data/wafi-datasets"))
sys.path.extend([str(_DS / "src"), str(_DS / ".venv/lib/python3.12/site-packages")])
from export_512b_pool import parse, convert, row, RAW, iter_jsonl_zst


def packets(requests):
    ids = {r["uid"]:r for r in random.Random(287).sample([x for x in requests if not x["calibration"]],200)}
    out = {}
    for file in ("attacks_in_scope","benign_full","benign_hard"):
        for rec in iter_jsonl_zst(RAW/"val"/(file+".jsonl.zst")):
            uid = rec["raw_sha256"]
            if uid in ids and uid not in out:
                out[uid] = json.dumps(dict(method=rec.get("method") or "GET",uri=rec.get("uri") or "/",
                    http_version=rec.get("http_version") or "HTTP/1.1",headers=rec.get("headers") or [],
                    body=rec.get("body") or "",body_b64=rec.get("body_b64"))).encode("ascii")+b"\n"
        if len(out)==len(ids):
            break
    assert len(out)==len(ids)
    return [(out[k],v["fields"]) for k,v in ids.items()]


def pack(arch,mode,rows,tok):
    inputs = [item for r in rows for item in windows(r,"raw" if mode=="raw" else "local")]
    data,codes = zip(*encode(arch,inputs,tok))
    codes = torch.tensor(codes,dtype=torch.int32)
    if mode=="decode":
        codes[:,1:] = 0
    if mode=="type":
        codes[:,3:] = 0
    lengths = torch.tensor([len(x) for x in data])
    if arch=="student":
        return [(torch.from_numpy(np.concatenate(data)),torch.nn.functional.pad(lengths.cumsum(0),(1,0)),codes)]
    out = []
    for ids in lengths.argsort().split(16 if arch=="teacher" else 128):
        x = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(data[i]) for i in ids],batch_first=True)
        out.append((x,lengths[ids],codes[ids]))
    return out


def stats(samples):
    return dict(n=len(samples),p50_us=round(float(np.median(samples)),2),
                p90_us=round(float(np.percentile(samples,90)),2),p95_us=round(float(np.percentile(samples,95)),2))


@torch.inference_mode()
def measure(name,fields,requests):
    arch,mode = name.split("_")
    model = make(arch).eval()
    ckpt = OUT/f"{name}_1.safetensors"
    load_model(model,str(ckpt))
    expected = np.load(OUT/f"{name}_1.npy")[:,0]
    tok = None
    if arch=="teacher":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    def forward(batches):
        return max(model(*x)[:,0].max().item() for x in batches)
    rng = random.Random(775)
    sample = []
    for lo,hi in ((1,128),(129,512),(513,1024),(1025,2048),(2049,65536)):
        ids = [i for i,f in enumerate(fields) if lo<=len(f["values"][0])<=hi and eligible(f)]
        sample.extend((f"{lo}-{hi}",i) for i in rng.sample(ids,min(48,len(ids))))
    rng.shuffle(sample)
    times = defaultdict(list)
    errors = []
    for tag,i in sample:
        batch = pack(arch,mode,[fields[i]],tok)
        value = forward(batch)
        errors.append(abs(value-float(expected[i])))
        t = perf_counter_ns()
        forward(batch)
        times[tag].append((perf_counter_ns()-t)/1000)
    latency, parse_times = [], []
    with subprocess.Popen([OUT/"classifier_fields","--structured"],stdin=-1,stdout=-1) as proc:
        parse(proc,requests[0][0])
        for packet,idx in requests:
            t = perf_counter_ns()
            answer = parse(proc,packet)
            rows = []
            for f in answer["fields"]:
                k,v = convert(f)
                if len(k[2])>=4:
                    sample_row = local_views(row(v))
                    if eligible(sample_row):
                        rows.append(sample_row)
            t1 = perf_counter_ns()
            value = forward(pack(arch,mode,rows,tok)) if rows else -np.inf
            latency.append((perf_counter_ns()-t)/1000)
            parse_times.append((t1-t)/1000)
            assert rows==[fields[i] for i in idx if eligible(fields[i])]
            if rows:
                errors.append(abs(value-float(expected[idx].max())))
    assert np.isfinite(errors).all()
    assert max(errors)<(.55 if arch=="teacher" else .03), (name,max(errors))
    result = dict(seed=1,weights=sha(ckpt),code=sha(OUT/"cpu.py"),threads=1,precision="fp32",
        unit="wall microseconds; request includes Rust export, IPC/JSON, feature construction, forward and max, not gateway latency",
        forward_by_raw_bytes={k:stats(times[k]) for k in sorted(times)},max_logit_diff=round(max(errors),6),
        request=stats(latency),export_and_decode=stats(parse_times))
    tmp = OUT/(name+"_cpu.json.pending")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(OUT/(name+"_cpu.json"))
    print(name,result["request"],"max logit diff",result["max_logit_diff"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fields = read("score")
    sample = packets(read("requests"))
    for name in sys.argv[1:]:
        measure(name,fields,sample)
