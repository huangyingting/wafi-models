"""Two-by-two ablation: same train and score rows, model, minibatches and losses."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from wafi_models.waf_attack.student_ngram_mlp import (
    BagStore, WafiAttackStudent, _max_per_text, _score_store, drop_ngrams,
)
from wafi_models.waf_attack.features import FeatureSpec, hash_ngrams, split_windows
from build_context_width_splits import read, W, local


def bags(job):
    rows, width, structure = job
    spec = FeatureSpec(single_pass_bytes=width, window_bytes=width, window_overlap=width//2)
    flat, counts = [], []
    for row in rows:
        start = len(flat)
        for view in row["views"]:
            for part in split_windows(view.encode(), spec):
                if structure:
                    desc = local(row, part.decode("utf8", "replace"))
                    part = b"\x01" + desc.encode() + b"\x02" + part
                flat.append(hash_ngrams(part, spec))
        counts.append(len(flat)-start)
    return np.concatenate(flat), np.array(list(map(len, flat))), np.array(counts)


def store(rows, width, structure, pool):
    jobs = [(rows[i:i+512], width, structure) for i in range(0, len(rows), 512)]
    return BagStore(pool.map(bags, jobs), torch.device("cuda"))


def fit(data, y, langs, seed, epochs):
    torch.manual_seed(seed)
    model = WafiAttackStudent().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.0001)
    batch = 512
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.004, total_steps=epochs*((len(data)+batch-1)//batch), pct_start=.1)
    gen = torch.Generator().manual_seed(seed)
    for e in range(epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(data), generator=gen).cuda().split(batch):
            i, o, owner = data.gather(ids)
            pred = _max_per_text(model(*drop_ngrams(i, o, .4)), owner, len(ids))
            bce = F.binary_cross_entropy_with_logits(pred[:,0], y[ids], reduction="none")
            loss = ((1-torch.exp(-bce))*bce).mean()+.3*F.binary_cross_entropy_with_logits(pred[:,1:], langs[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            sched.step()
            total += loss.item()*len(ids)
        if e in (0, epochs-1):
            print("seed", seed, "epoch", e+1, round(total/len(data), 5), flush=True)
    return model


def run(smoke):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    tr, va = read("fit"), read("score")
    if smoke:
        tr,va = tr[:2049], va[:512]
    y = torch.tensor([float(r["label"]) for r in tr], device="cuda")
    masks = torch.tensor([r["mask"] for r in tr], device="cuda")
    langs = ((masks[:,None] >> torch.arange(13, device="cuda")) & 1).float()
    active = np.array([r["active"] for r in va])
    import multiprocessing as mp
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as pool:
        for width, structure in ((128,False),(128,True),(512,False),(512,True)):
            label = f"s{width}"+("_local" if structure else "")
            start = monotonic()
            train, val = (store(rows,width,structure,pool) for rows in (tr,va))
            print(label, "bags", len(train.bag_len), len(val.bag_len), "gpu GB",
                  round(torch.cuda.memory_allocated()/1e9,2), flush=True)
            for seed in ([1] if smoke else [1,2,3]):
                model = fit(train, y, langs, seed, 1 if smoke else 12)
                score = _score_store(model,val,batch=512)
                assert score.shape == (len(va),) and np.isfinite(score).all()
                if not smoke:
                    prefix = W / f"{label}_{seed}"
                    save_file(model.state_dict(), str(prefix)+".safetensors")
                    np.save(str(prefix)+".npy",np.where(active,score,-np.inf))
                del model
            del train,val
            torch.cuda.empty_cache()
            print(label, "finished", round(monotonic()-start,1), "s", flush=True)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
