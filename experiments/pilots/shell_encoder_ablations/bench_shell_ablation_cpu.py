"""Same raw parsed requests and batch-one path for the head comparisons."""
import random
from train_shell_readout_heads import *
from train_shell_students import Student
from train_shell_byte_encoders import Sequence
from train_shell_shift_attention import Shift


def encoder(name):
    model=Student(name) if name in STUDENTS else Shift() if name=="shift" else Sequence(name)
    model.eval()
    load_model(model,str((SRC if name in REF else ROOT)/f"{name}.safetensors"))
    return model


@torch.inference_mode()
def timing(name,rows,values,tags,sample):
    local=encoder(name)
    head=request_net(tags,97 if name in STUDENTS else 65).eval()
    load_model(head,str(ROOT/f"{name}_head.safetensors"))
    expected=np.load(ROOT/f"{name}_pool.npy")
    top=np.load(ROOT/f"{name}_max.npy")
    def score(r):
        fields=r["fields"]
        blocks=[list(parts(values[f[0]])) for f in fields]
        inputs=[part for block in blocks for part in block]
        order=np.argsort(list(map(len,inputs)))
        z=torch.empty((len(order),97 if name in STUDENTS else 65))
        for start in range(0,len(order),32):
            idx=order[start:start+32]
            x=torch.from_numpy(tensorize([inputs[i] for i in idx])).int()
            h,y,_=local(x)
            z[idx]=torch.cat([h[:,:64],y,h[:,64:]],1)
        owners=torch.from_numpy(np.repeat(np.arange(len(blocks)),list(map(len,blocks))))
        h=reduce_max(z,owners,len(fields))
        t=h[:,64].max().item()
        first=time.perf_counter_ns()
        keys=torch.from_numpy(tensorize([f[1] for f in fields])).int()
        context=torch.tensor([f[2] for f in fields])
        out=head(h[None],keys[None],context[None],torch.ones((1,len(fields)),dtype=torch.bool))
        return t,out.item(),first
    elapsed=[];diff=[]
    for i in sample[:8]+sample:
        start=time.perf_counter_ns()
        t,out,first=score(rows[i])
        elapsed.append(((first-start)*1e-6,(time.perf_counter_ns()-start)*1e-6))
        diff.append(max(abs(t-float(top[i])),abs(out-float(expected[i]))))
    assert np.isfinite(diff).all() and max(diff)<.04,(name,max(diff))
    x=np.array(elapsed[8:])
    stats=dict(n=len(sample),max_logit_difference=max(diff),
               parameter_count=sum(p.numel() for p in local.parameters()),
               head_parameters=sum(p.numel() for p in head.parameters()),
               **{k:np.percentile(x[:,i],[50,95]).round(4).tolist() for i,k in enumerate(("max","pool"))})
    (ROOT/f"{name}_cpu.json").write_text(json.dumps(stats,indent=2))
    print(name,stats["pool"],round(max(diff),5),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows,values,tags=requests()
    val=[r for r in rows if not r["train"]]
    ids=random.Random(775).sample([i for i,r in enumerate(val) if not r["cal"]],100)
    pending=sys.argv[1:] or [*REF,*STUDENTS,*OTHERS]
    stop=time.monotonic()+660
    while pending:
        for name in list(pending):
            if not (ROOT/f"{name}.done").exists():continue
            if not (ROOT/f"{name}_cpu.json").exists():timing(name,val,values,tags,ids)
            pending.remove(name)
        if pending:
            if time.monotonic()>stop:raise RuntimeError(pending)
            time.sleep(3)
