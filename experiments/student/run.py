"""Train a recipe and compare it with the champion.

    run.py champion                       train the champion again, seeds 1 2 3
    run.py try NAME key=value ...         champion recipe with changes, seed 1
    run.py try NAME key=value ... --seeds 1 2 3
    run.py promote NAME                   accept NAME as the champion if it passes every rule
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from common import OUT
from lib import Data, Recipe, Referee, exam_scores, holdout_scores, train

CHAMPION = Path(__file__).with_name("champion.json")
RUNS = OUT / "runs"
LEDGER = OUT / "ledger.jsonl"


def data_id():
    return json.loads((OUT / "data.json").read_text())["sha256"]["train.npz"][:12]


def run_seed(name, recipe, seed, data):
    """Trains four models: one on everything and one without each group of sources. Returns their scores."""
    path = RUNS / name / f"seed{seed}.npz"
    if path.exists():
        with np.load(path) as f:
            assert Recipe(**json.loads(str(f["recipe"]))) == recipe, f"{name} was trained with another recipe"
            assert str(f["data_id"]) == data_id(), f"{name} was trained on other data"
            return {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}, data
    data = data or Data(recipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = lambda text: print(name, text, flush=True)
    start = time.monotonic()
    model = train(data, seed, log=log)
    out = dict(zip(("val", "val_long"), exam_scores(data, model)), val_fold=[], hold=0)
    save = lambda model, tail: save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path.with_name(f"seed{seed}{tail}.safetensors"))
    save(model, "")
    hold = []
    for k in range(3):
        model = train(data, seed, k)
        save(model, f"_fold{k}")
        out["val_fold"].append(exam_scores(data, model)[0])
        hold.append(holdout_scores(data, model, k))
    out["val_fold"] = np.stack(out["val_fold"])
    out["hold"] = np.nanmax(hold, 0)
    np.savez(path, recipe=json.dumps(recipe.dump()), data_id=data_id(), **out)
    log(f"seed {seed} finished in {time.monotonic() - start:.0f} s")
    return out, data


def run(name, recipe, seeds):
    data, out = None, []
    for seed in seeds:
        scores, data = run_seed(name, recipe, seed, data)
        out.append(scores)
    return out


def mean(reports):
    first = reports[0]
    if isinstance(first, dict):
        return {k: mean([r[k] for r in reports]) for k in first}
    return np.round(np.mean(reports, 0), 3).tolist()


def verdict(new, old, diff, seeds):
    """Reasons for not replacing the champion. Empty when every rule holds."""
    why = []
    if diff["delta"] < 0.3 or diff["ci95"][0] <= 0:
        why.append("gain is below 0.3 or not certain")
    for cap, score in new["caps"].items():
        if score < old["caps"][cap]:
            why.append(f"score falls when a value counts at most {cap} times" if cap != "None" else "score falls when every request counts")
    for b in ("0.001", "0.005"):
        if new[b]["long_miss"] > old[b]["long_miss"] + 2:
            why.append(f"long fields miss more at {b}")
        if new[b]["long_benign_alarm"] > 1.25 * old[b]["long_benign_alarm"]:
            why.append(f"long benign fields alarm more at {b}")
    if len(seeds) < 3:
        why.append("needs 3 seeds")
    return why


def show(name, r):
    a, b = r["0.001"], r["0.005"]
    print(f"{name:22s} score {r['score']:6.2f} capped {r['caps']['10']:6.2f} | 0.1%: select {a['select_macro']:5.1f} holdout {a['holdout_macro']:5.1f} all {a['detected']:5.1f} "
          f"new {a['new_source']:5.1f} long miss {a['long_miss']:4.1f} alarm {a['alarm']:.2f} | 0.5%: select {b['select_macro']:5.1f} holdout {b['holdout_macro']:5.1f} "
          f"all {b['detected']:5.1f} new {b['new_source']:5.1f} long miss {b['long_miss']:4.1f} alarm {b['alarm']:.2f} long {b['long_benign_alarm']:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("champion", "try", "promote"))
    p.add_argument("name", nargs="?")
    p.add_argument("changes", nargs="*")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--why", default="")
    p.add_argument("--memory", type=float, default=0.12)
    a = p.parse_intermixed_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(a.memory)
    doc = json.loads(CHAMPION.read_text())
    referee = Referee()
    seeds = a.seeds or ([1] if a.action == "try" else [1, 2, 3])
    champion = run(doc["name"], Recipe.load(CHAMPION), sorted({1, 2, 3, *seeds}))
    old = [champion[i - 1] for i in seeds]
    # Runs of one recipe differ by about a point, so the champion is always its average over all its seeds.
    base = mean([referee.report(x) for x in champion])
    show(doc["name"], base)
    if a.action == "champion":
        return
    if a.action == "try":
        changes = dict(c.split("=", 1) for c in a.changes)
        recipe = Recipe.load(CHAMPION, **changes)
    else:
        with np.load(RUNS / a.name / "seed1.npz") as f:
            recipe = Recipe(**json.loads(str(f["recipe"])))
        changes = {k: v for k, v in recipe.dump().items() if v != doc["recipe"].get(k, getattr(Recipe(), k))}
    new = run(a.name, recipe, seeds)
    result = mean([referee.report(x) for x in new])
    show(a.name, result)
    diff = referee.compare(new, old)
    diff["to_average"] = {c: round(result["caps"][c] - base["caps"][c], 3) for c in result["caps"]}
    why = verdict(result, base, diff, seeds)
    print("difference", diff, "| replace champion:", "yes" if not why else "no, " + "; ".join(why), flush=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(dict(time=time.strftime("%F %T"), action=a.action, name=a.name, against=doc["name"], changes=changes, why=a.why,
                                seeds=seeds, difference=diff, blocked=why, result=result, data=data_id())) + "\n")
    if a.action == "promote":
        assert not why, why
        CHAMPION.write_text(json.dumps(dict(name=a.name, replaces=doc["name"], recipe=recipe.dump(), score=result["score"]), indent=2) + "\n")
        print("new champion", a.name)


if __name__ == "__main__":
    main()
