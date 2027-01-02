"""Offline, fixed decisions on the external suites. No traffic written to disk."""
import os,time,json,random
from collections import Counter
import multiprocessing as mp
from multiprocessing.util import Finalize
import numpy as np
import run_shell_cascade_inference as engine

from load_external_shell_suites import cases
from freeze_shell_cascade import P,sha


def init():
    global proc
    proc=engine.exporter()
    Finalize(None,proc.__exit__,args=(None,None,None),exitpriority=10)
    # Only benign fixed data to warm both encoders.
    with engine.torch.inference_mode():
        packed=engine.pack([(b"ordinary text",b"q",[0]*6)])
        for model in ("student","shift"):
            engine.classify(model,packed)


def work(case):
    return engine.run(proc,case)


def validate():
    engine.setup()
    print("frozen",sha(P/"lock.json"),flush=True)
    start=time.monotonic()
    with mp.get_context("fork").Pool(8,initializer=init) as pool:
        for name in ("temporal","params","csic","blaze"):
            dest=P/f"{name}.jsonl"
            if dest.exists():raise FileExistsError(dest)
            n=Counter()
            tmp=dest.with_suffix(".partial")
            with tmp.open("w") as f:
                for i,r in enumerate(pool.imap_unordered(work,cases(name),chunksize=16),1):
                    n[r[0],r[1]]+=1
                    f.write(json.dumps(r,allow_nan=False)+"\n")
                    if i%5000==0:
                        f.flush()
                        print(name,i,round(time.monotonic()-start,2),flush=True)
            tmp.replace(dest)
            print(name,n,round(time.monotonic()-start,2),flush=True)
        pool.close()
        pool.join()


if __name__=="__main__":validate()
