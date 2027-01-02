"""Bounded local postprocessing; never score or report a partially written checkpoint."""
import fcntl
import json
import time
import torch
from eval_gram_models import DIR,MODELS,WIDTHS,run,save


def completed(seed,windows):
    return all((DIR/f"{a}_{w}_{s}.json").is_file() for a in MODELS for w in windows for s in range(1,seed+1))


def verify(doc,seeds,widths):
    assert len(doc["conditions"])==len(MODELS)*len(widths)+2
    for k,v in doc["conditions"].items():
        for budget in ("0.001","0.005"):
            stats=v["metrics"][budget]
            assert [stats[n]["n"] for n in ("attacks","benign","calibration","new_source","very_long_attack")]==[21066,13251,7083,970,184]
            assert len(stats["attacks"]["counts"])==seeds
            assert v["details"][budget]["paired"]["n"]==3563
            assert len(stats["target_by_family"])==13
        if k.startswith("ngram_"):
            continue
        assert len(v["timing"]["cpu_us_p50_p90"])==4 and v["timing"]["max_abs_logit_diff"]<.05
    if seeds==3:
        n=len(doc["conditions"])
        assert len(doc["intervals"])==n*(n-1)//2


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    deadline=time.monotonic()+12*3600
    for seeds,widths,label in ((1,(512,),"first512"),(1,WIDTHS,"1seeds"),(2,WIDTHS,"2seeds"),(3,WIDTHS,"3seeds")):
        path=DIR/f"comparison_{label}.json"
        print("Waiting for",seeds,widths,flush=True)
        with (DIR/"train.lock").open("rb") as f:
            while not completed(seeds,widths):
                if time.monotonic()>deadline:
                    raise SystemExit("Time limit reached; restart after checking the training log")
                try:
                    fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(30)
                else:
                    if not completed(seeds,widths):
                        raise SystemExit("Training exited early; inspect train.log")
        if path.exists():
            verify(json.loads(path.read_text()),seeds,widths)
            continue
        data=run(list(range(1,seeds+1)),widths,MODELS,True)
        save(path,data)
        verify(json.loads(path.read_text()),seeds,widths)
        print("Verified",path.name,flush=True)
