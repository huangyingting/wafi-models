"""Score only the existing frozen validation pairs. Never synthesize or optimize examples."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from safetensors.torch import load_model
import torch
from build_context_width_splits import W,read
from train_context_student import WafiAttackStudent,store,_score_store


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=read("width/pairs")
    assert all(a["pair_id"]==b["pair_id"]==i for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])))
    for w in (512,1024):
        with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as pool:
            data=store(rows,w,True,pool)
        base=W/("fullpool" if w==512 else "window1024")
        for kind in ("natural","expanded"):
            for seed in (1,2,3):
                dest=W/"width"/f"student_{kind}_{w}_{seed}_pairs.npy"
                if dest.exists():continue
                model=WafiAttackStudent()
                load_model(model,str(base/f"{kind}_{seed}.safetensors"))
                scores=_score_store(model.cuda(),data,batch=512)
                assert np.isfinite(scores).all() and len(scores)==len(rows)
                np.save(dest,scores)
                print(dest.name,len(scores),flush=True)
