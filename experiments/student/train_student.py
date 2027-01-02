"""Train a recipe and compare it with the champion.

    train_student.py champion                       train the champion again, seeds 1 2 3
    train_student.py try NAME key=value ...         champion recipe with changes, seed 1
    train_student.py try NAME key=value ... --seeds 1 2 3
    train_student.py promote NAME                   accept NAME as the champion if it passes every rule
"""
import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import OUT, WORK
from student_model import DEVICE, Recipe, Referee, exam_scores, holdout_scores, train

CHAMPION = Path(__file__).with_name("champion.json")
RUNS = OUT / "runs"
FEW_ALARMS = 0.1  # percent of long benign requests, which are 29% of all, so at most 0.03% of all requests
LEDGER = OUT / "ledger.jsonl"


def data_id():
    return json.loads((OUT / "data.json").read_text())["sha256"]["train.npz"][:12]


def run_seed(name, recipe, seed, data, runs=RUNS):
    """Trains four models: one on everything and one without each group of sources. Returns their scores."""
    path = runs / name / f"seed{seed}.npz"
    if path.exists():
        with np.load(path) as f:
            assert type(recipe)(**json.loads(str(f["recipe"]))) == recipe, f"{name} was trained with another recipe"
            assert str(f["data_id"]) == data_id(), f"{name} was trained on other data"
            return {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}, data
    data = data or recipe.data()
    path.parent.mkdir(parents=True, exist_ok=True)
    log = lambda text: print(name, text, flush=True)
    start = time.monotonic()
    made_from = dict(recipe=json.dumps(recipe.dump()), data_id=data_id())

    def fitted(fold=None):
        """The trained model. An interrupted seed continues with the models it already saved."""
        file = path.with_name(f"seed{seed}{'' if fold is None else f'_fold{fold}'}.safetensors")
        if file.exists():
            with safe_open(file, "pt") as f:
                note = f.metadata() or {}
                if note.get("data_id") == data_id() and type(recipe)(**json.loads(note["recipe"])) == recipe:
                    model = recipe.model().to(DEVICE)
                    model.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
                    return model
        model = train(data, seed, fold, log)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, file.with_suffix(".part"), made_from)
        file.with_suffix(".part").rename(file)
        return model

    model = fitted()
    out = dict(zip(("val", "val_long"), exam_scores(data, model)), val_fold=[], hold=0)
    hold = []
    for k in range(3):
        model = fitted(k)
        out["val_fold"].append(exam_scores(data, model)[0])
        hold.append(holdout_scores(data, model, k))
    out["val_fold"] = np.stack(out["val_fold"])
    out["hold"] = np.nanmax(hold, 0)
    np.savez(path, **made_from, **out)
    log(f"seed {seed} finished in {time.monotonic() - start:.0f} s")
    return out, data


def run(name, recipe, seeds, runs=RUNS):
    data, out = None, []
    for seed in seeds:
        scores, data = run_seed(name, recipe, seed, data, runs)
        out.append(scores)
    return out


def mean(reports):
    first = reports[0]
    if isinstance(first, dict):
        return {k: mean([r[k] for r in reports]) for k in first}
    return np.round(np.mean(reports, 0), 3).tolist()


def hidden(folder, name):
    """Percent of attacks found inside padding at each budget, from `transformer/hide.py`."""
    file = WORK / "hide" / f"{folder.name}.{name}.json"
    if not file.exists():
        return None
    return {b: (d["trained"] + d["new"]) / 2 for b, d in json.loads(file.read_text())["mean"].items()}


def verdict(new, old, diff, seeds, pads=(None, None)):
    """Reasons for not replacing the champion. Empty when every rule holds. `pads`: `hidden` of both."""
    why = []
    gain = None if None in pads else min(pads[0][b] - pads[1][b] for b in pads[0])
    # Finding attacks that hide in long content is worth a champion of its own, if the score holds within the noise of a rerun.
    closes = gain is not None and gain >= 10 and diff["delta"] >= 0 and diff["ci95"][0] > -1
    if gain is None:
        why.append("run transformer/hide.py on both first")
    elif gain < -2:
        why.append("padding hides more attacks")
    if not closes and (diff["delta"] < 0.3 or diff["ci95"][0] <= 0):
        why.append("gain is below 0.3 or not certain")
    for cap, score in new["caps"].items():
        if score < old["caps"][cap] - 0.5 * closes:
            why.append(f"score falls when a value counts at most {cap} times" if cap != "None" else "score falls when every request counts")
    for b in ("0.001", "0.005"):
        if new[b]["long_miss"] > old[b]["long_miss"] + 2:
            why.append(f"long fields miss more at {b}")
        if new[b]["long_benign_alarm"] > max(1.25 * old[b]["long_benign_alarm"], FEW_ALARMS):
            why.append(f"long benign fields alarm more at {b}")
    if len(seeds) < 3:
        why.append("needs 3 seeds")
    return why


def show(name, r):
    a, b = r["0.001"], r["0.005"]
    print(f"{name:22s} score {r['score']:6.2f} capped {r['caps']['10']:6.2f} | 0.1%: select {a['select_macro']:5.1f} holdout {a['holdout_macro']:5.1f} all {a['detected']:5.1f} "
          f"new {a['new_source']:5.1f} long miss {a['long_miss']:4.1f} alarm {a['alarm']:.2f} | 0.5%: select {b['select_macro']:5.1f} holdout {b['holdout_macro']:5.1f} "
          f"all {b['detected']:5.1f} new {b['new_source']:5.1f} long miss {b['long_miss']:4.1f} alarm {b['alarm']:.2f} long {b['long_benign_alarm']:.3f}", flush=True)


def main(kind=Recipe, home=CHAMPION, folder=OUT):
    """`kind`, `home` and `folder`: recipe type, champion file and output folder of a path."""
    runs = folder / "runs"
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
    doc = json.loads(home.read_text())
    referee = Referee()
    seeds = a.seeds or ([1] if a.action == "try" else [1, 2, 3])
    champion = run(doc["name"], kind.load(home), sorted({1, 2, 3, *seeds}), runs)
    old = [champion[i - 1] for i in seeds]
    # Runs of one recipe differ by about a point, so the champion is always its average over all its seeds.
    base = mean([referee.report(x) for x in champion])
    show(doc["name"], base)
    if a.action == "champion":
        return
    if a.action == "try":
        changes = dict(c.split("=", 1) for c in a.changes)
        recipe = kind.load(home, **changes)
    else:
        with np.load(runs / a.name / "seed1.npz") as f:
            recipe = kind(**json.loads(str(f["recipe"])))
        changes = {k: v for k, v in recipe.dump().items() if v != doc["recipe"].get(k, getattr(kind(), k))}
    new = run(a.name, recipe, seeds, runs)
    result = mean([referee.report(x) for x in new])
    show(a.name, result)
    diff = referee.compare(new, old)
    diff["to_average"] = {c: round(result["caps"][c] - base["caps"][c], 3) for c in result["caps"]}
    pads = hidden(folder, a.name), hidden(folder, doc["name"])
    why = verdict(result, base, diff, seeds, pads)
    print("difference", diff, "| replace champion:", "yes" if not why else "no, " + "; ".join(why), flush=True)
    with (folder / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(dict(time=time.strftime("%F %T"), action=a.action, name=a.name, against=doc["name"], changes=changes, why=a.why,
                                seeds=seeds, difference=diff, padded=pads, blocked=why, result=result, data=data_id())) + "\n")
    if a.action == "promote":
        assert not why, why
        home.write_text(json.dumps(dict(name=a.name, replaces=doc["name"], recipe=recipe.dump(), score=result["score"]), indent=2) + "\n")
        print("new champion", a.name)


if __name__ == "__main__":
    main()
