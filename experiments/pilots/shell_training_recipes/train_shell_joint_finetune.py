"""Matched continuation experiment. The only new supervision is from marked train fields."""
from train_shell_loss_recipes import *


class Joint:
    def __init__(self,data):
        self.data=data
        with np.load(OLD/"local.npz") as local:
            x=local["data"]
            self.lengths=np.count_nonzero(x,axis=1)
            self.x=torch.from_numpy(x).cuda().int()
            self.count=local["counts"]
        self.first=self.count.cumsum()-self.count
        self.ids=data.val.cpu().numpy()
        self.marked=np.array([f[3] for r in data.rows for f in r["fields"]])
        self.ordered=np.argsort(self.lengths,kind="stable")
        self.encoder=Encoder("cnn").cuda()
        load_model(self.encoder,str(OLD/"cnn_syntax.safetensors"))

    def fetch(self,batch):
        n=self.data.n[batch]
        pos=np.arange(n.max())[None,:]
        ok=pos<n[:,None]
        ix=self.data.start[batch,None]+np.minimum(pos,n[:,None]-1)
        ids,inv=np.unique(self.ids[ix].ravel(),return_inverse=True)
        counts=self.count[ids]
        owner=np.repeat(np.arange(len(ids)),counts)
        windows=np.arange(len(owner))+(self.first[ids]-counts.cumsum()+counts)[owner]
        # Bucket without dropping windows. Re-use identical values inside each batch.
        order=np.argsort(self.lengths[windows],kind="stable")
        chunks=[]
        for i in range(0,len(order),384):
            j=windows[order[i:i+384]]
            chunks.append(self.encoder(self.x[j,:self.lengths[j[-1]]])[:,:65])
        local=reduce_max(torch.cat(chunks),torch.as_tensor(owner[order],device="cuda"),len(ids))
        h=local[torch.as_tensor(inv.reshape(ix.shape),device="cuda")]
        key=torch.as_tensor(ix,device="cuda")
        valid=torch.as_tensor(ok,device="cuda")
        marked=torch.as_tensor(self.marked[ix]&ok,device="cuda")
        return (h,self.data.key[key],self.data.meta[key],valid),marked

    @torch.inference_mode()
    def encode(self):
        self.encoder.eval()
        z=torch.empty((len(self.lengths),65),device="cuda")
        for i in range(0,len(self.ordered),384):
            ix=self.ordered[i:i+384]
            z[ix]=self.encoder(self.x[ix,:self.lengths[ix[-1]]])[:,:65]
        owner=torch.as_tensor(np.repeat(np.arange(len(self.count)),self.count),device="cuda")
        return reduce_max(z,owner,len(self.count))


def train_joint(data,tags,mode,cache):
    torch.manual_seed(SEED)
    net=RequestNet(tags,False).cuda()
    masked=mode.startswith("mask_")
    load_model(net,str(P/("mask.safetensors" if masked else "base.safetensors")))
    joint=None if mode.endswith("continue") else Joint(data)
    rng=torch.Generator(device="cuda").manual_seed(SEED+4)
    groups=[dict(params=net.parameters(),lr=.0002)]
    if joint:
        groups.append(dict(params=joint.encoder.parameters(),lr=.0001))
        ids=np.flatnonzero(data.train)[:48]
        with torch.no_grad():
            inputs,_=joint.fetch(ids)
            ref=data.fetch(ids,cache)
            assert torch.allclose(inputs[0][inputs[3]],ref[0][ref[3]],atol=.0002,rtol=.0001)
    # Make the dropout stream identical after initialization in all conditions.
    torch.manual_seed(SEED+4)
    opt=torch.optim.AdamW(groups,fused=True)
    params=[p for g in opt.param_groups for p in g["params"]]
    plans=[data.batches(True,SEED+ep) for ep in (4,5)]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,sum(map(len,plans)))
    t=time.monotonic()
    print(mode,"begin",flush=True)
    for ep,batches in enumerate(plans):
        total=torch.zeros((),device="cuda")
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            if joint:
                inputs,marked=joint.fetch(batch)
            else:
                inputs=data.fetch(batch,cache)
            if masked:
                h,key,meta,ok=inputs
                hide=torch.rand((len(batch),1,1),device="cuda",generator=rng)<.30
                inputs=(h,key.masked_fill(hide,0),meta.masked_fill(hide,0),ok)
            z=net(*inputs)
            y=data.label[batch]
            bce=F.binary_cross_entropy_with_logits(z,y)
            loss=bce
            if mode=="joint_targets":
                # Only the marked field(s) in positives; all valid fields of benign requests.
                valid=inputs[3] & (marked | (y[:,None]==0))
                evidence=inputs[0][:,:,64].masked_fill(~valid,-torch.inf).amax(1)
                loss=loss+.15*F.binary_cross_entropy_with_logits(evidence,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            total+=bce.detach()*len(batch)
        print(mode,ep+1,round(total.item()/data.train.sum(),6),round(time.monotonic()-t,1),
              round(torch.cuda.max_memory_allocated()/1e9,2),"GB peak",flush=True)
    h=cache
    if joint:
        save_file(joint.encoder.state_dict(),str(P/f"{mode}_encoder.safetensors"))
        h=joint.encode()
        assert torch.isfinite(h).all()
    score(net,data,h,mode)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.085)
    rows,tags=get_data()
    data=Requests(rows)
    cache=torch.from_numpy(np.load(OLD/"cnn_syntax.npy")).cuda()
    for mode in (sys.argv[1:] or ("continue","joint","joint_targets")):
        assert mode in ("continue","joint","joint_targets","mask_continue","mask_joint")
        train_joint(data,tags,mode,cache)
