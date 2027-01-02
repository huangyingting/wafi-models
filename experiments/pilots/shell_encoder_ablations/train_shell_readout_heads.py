from shell_ablation_shared import *

STUDENTS=["student","tiny","nodrop","case","unigram","medium","fastlr","student_syntax"]
OTHERS=["cnn_lower","ngram_t","rope_near","t_lower","near","wide","rope","longer"]
REF=["cnn","transformer","cnn_syntax","transformer_syntax"]


def get_features(name):
    return SRC/f"{name}.npy" if name in REF else ROOT/f"{name}_features.npy"


def request_net(tags,width):
    net=RequestNet(tags,False)
    if width!=65:
        orig=net.fields[0]
        extra=width-65
        # Column 64 is the local logit. Preserve initial weights for the common features.
        net.fields[0]=nn.Linear(orig.in_features+extra,48)
        with torch.no_grad():
            net.fields[0].weight[:,:65]=orig.weight[:,:65]
            net.fields[0].weight[:,width:]=orig.weight[:,65:]
            net.fields[0].bias.copy_(orig.bias)
    return net


def fit(data,tags,name):
    h=torch.from_numpy(np.load(get_features(name))).cuda()
    assert torch.isfinite(h).all() and h.shape[1] in (65,97)
    rows=[r for r in data.rows if not r["train"]]
    def record(k,z):
        assert np.isfinite(z).all()
        np.save(ROOT/f"{name}_{k}.npy",z)
        result=metrics(rows,z,.005)
        print(name,k,"observed/matched",*[f"{result[j]['pct']:.2f}/{result[j]['matched_pct']:.2f}"
                  for j in ("fpr","recall","unseen","long_miss")],flush=True)
    local=h[data.val,64].cpu().numpy()
    record("max",np.maximum.reduceat(local,data.start)[~data.train])
    torch.manual_seed(SEED)
    net=request_net(tags,h.shape[1]).cuda()
    plans=[data.batches(True,SEED+i) for i in range(4)]
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,sum(map(len,plans)))
    for batches in plans:
        for ids in batches:
            logits=net(*data.fetch(ids,h))
            loss=F.binary_cross_entropy_with_logits(logits,data.label[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
    net.eval()
    with torch.inference_mode():
        out=torch.full_like(data.label,torch.nan)
        for ids in data.batches(False,0):
            out[ids]=net(*data.fetch(ids,h))
        z=out.cpu().numpy()[~data.train]
    save_file(net.state_dict(),str(ROOT/f"{name}_head.safetensors"))
    record("pool",z)
    if name in ("cnn","cnn_syntax"):
        assert np.corrcoef(z,np.load(SRC/f"{name}_pool_scores.npy"))[0,1]>.999
    (ROOT/f"{name}.done").write_text(sha(ROOT/f"{name}_pool.npy")+"\n")


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.05)
    rows,values,tags=requests()
    data=Requests(rows)
    pending=sys.argv[1:] or [*REF,*STUDENTS,*OTHERS]
    stop=time.monotonic()+720
    while pending:
        for name in list(pending):
            if name not in REF and not (ROOT/f"{name}_local.json").exists():continue
            if not (ROOT/f"{name}.done").exists():fit(data,tags,name)
            pending.remove(name)
        if pending:
            if time.monotonic()>stop:raise RuntimeError(pending)
            time.sleep(3)
