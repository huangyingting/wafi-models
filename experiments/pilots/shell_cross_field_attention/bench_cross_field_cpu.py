"""Benchmark one request at a time from full structured fields, without activation caching."""
from train_cross_field_transformer import Network,torch,P,np,json
from pack_request_tokens import OLD,pack
from safetensors.torch import load_model
import pickle,time,random,sys
import pyarrow.parquet as pq


def load():
    rows=pq.read_table(OLD/"val.parquet").to_pylist()
    keys={(r["uid"],r["index"]):r["key"] for r in pq.read_table(P/"val_keys.parquet").to_pylist()}
    for r in rows:
        for i,f in enumerate(r["items"]):
            f["key"]=keys.get((r["uid"],i),f["key"])
    return rows


def inputs(row,vocab,mode):
    windows=list(pack(row,vocab))
    tokens=np.concatenate([w[0] for w in windows])
    if mode=="nohost":tokens[np.concatenate([w[2] for w in windows])]=257
    pos=[];wid=[];cu=[];offset=0
    for j,(x,n,_) in enumerate(windows):
        pos.append(torch.arange(len(x)))
        wid.append(torch.full((len(x),),j))
        mask=None
        if mode=="blocked":
            seg=torch.from_numpy(np.repeat(np.arange(len(n)),n))
            mask=seg[None,:]==seg[:,None]
        cu.append((offset,offset+len(x),mask))
        offset+=len(x)
    return torch.from_numpy(tokens).int(),torch.cat(pos),cu,None,torch.cat(wid),torch.zeros(len(windows),dtype=torch.long),len(windows),1


@torch.inference_mode()
def bench(rows,mode):
    net=Network().eval()
    load_model(net,str(P/f"{mode}.safetensors"))
    vocab=json.loads((P/"vocab.json").read_text())
    expected=np.load(P/f"{mode}.npy")
    n=np.load(P/"val.npz")["n"]
    rng=random.Random(888)
    stats={};diff=[]
    for label,k,count in (("single",n==1,120),("multi",n>1,48)):
        sample=rng.sample([i for i,r in enumerate(rows) if k[i] and not r["cal"]],count)
        for i in sample[:3]:net(*inputs(rows[i],vocab,mode))
        times=[]
        for i in sample:
            start=time.perf_counter_ns()
            data=inputs(rows[i],vocab,mode)
            z=net(*data).item()
            times.append((time.perf_counter_ns()-start)/1e6)
            diff.append(abs(z-float(expected[i])))
        stats[label]=dict(n=count,p50_ms=round(float(np.median(times)),4),p95_ms=round(float(np.percentile(times,95)),4))
        print(mode,label,stats[label],flush=True)
    assert np.isfinite(diff).all()
    stats["cpu_fp32_vs_gpu_bf16_abs_logit_difference"]=np.percentile(diff,[50,95,100]).tolist()
    (P/f"cpu_{mode}.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows=load()
    for mode in sys.argv[1:]:bench(rows,mode)
