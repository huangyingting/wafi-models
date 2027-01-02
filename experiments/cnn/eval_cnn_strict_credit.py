"""Is an attack caught for the right reason? Scores stored models again without the harmless fields of attack requests.

    eval_cnn_strict_credit.py train              the Student champion again, because its path kept no models without a group of sources
    eval_cnn_strict_credit.py score [I N]        every stored run, or part I of N
    eval_cnn_strict_credit.py judge              all runs against the champion, under both ways of counting

A request is as suspicious as its worst field. When every request of a source carries `Host: localhost` and that value
passes the cutoff by a hair, the whole source counts as caught although no payload was recognised. Here a field of an
attack request counts only when no normal request carries the same value. Normal requests keep all their fields, so the
cutoffs do not move.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import OUT, CnnRecipe
import numpy as np
from paths import OUT as SHARED
from student_model import DEVICE, Recipe, Referee, by_request
from train_student import CHAMPION, mean, run_seed, verdict
from safetensors.torch import load_file

HOME = OUT / "credit"


def harmless():
    """Values that some normal request carries: one flag per training value and one per validation value."""
    t, e = (dict(np.load(SHARED / f"{n}.npz")) for n in ("train", "exam"))
    texts = []
    for x in (t, e):
        end = x["lengths"][: len(x["views"])].cumsum()
        data = x["data"][: end[-1]].tobytes()
        texts.append([data[a:b] for a, b in zip(end - x["lengths"][: len(end)], end)])
    attack = {texts[0][i] for i in np.unique(t["value"][t["label"] == 1])}
    normal = {texts[0][i] for i in np.unique(t["value"][t["label"] == 0])}
    benign = np.repeat(e["label"] == 0, e["counts"])
    normal |= {texts[1][i] for i in np.unique(e["fields"][benign])}
    return t, e, *(np.array([x in normal and x not in attack for x in s]) for s in texts)


def jobs():
    """Side, name, folder and recipe type of every run that kept its models. A whole-request model has no field score."""
    yield "student", "a3_freq", HOME / "runs/a3_freq", Recipe
    for side, root, kind in (("student", SHARED, Recipe), ("cnn", OUT, CnnRecipe)):
        for folder in sorted((root / "runs").iterdir()):
            if (folder / "seed1_fold0.safetensors").exists() and folder.name != "w1_request":
                yield side, folder.name, folder, kind


def score(part=0, parts=1):
    t, e, skip_train, skip_exam = harmless()
    used = np.unique(t["hold_fields"])
    attack = e["label"] == 1
    for side, name, folder, kind in list(jobs())[part::parts]:
        home = HOME / side / name
        home.mkdir(parents=True, exist_ok=True)
        tables = None
        for file in sorted(folder.glob("seed?.npz")):
            if (home / file.name).exists():
                continue
            with np.load(file) as f:
                run = {k: f[k] for k in f.files}
            recipe = kind(**json.loads(str(run["recipe"])))
            tables = tables or (recipe.table(t["data"], t["lengths"], t["views"]), recipe.table(e["data"], e["lengths"], e["views"]))

            def model(fold=""):
                m = recipe.model().to(DEVICE)
                m.load_state_dict(load_file(file.with_name(f"{file.stem}{fold}.safetensors"), device=str(DEVICE)))
                return m

            val = tables[1].score(model(), np.arange(len(e["views"])))
            assert np.abs(by_request(val, e["fields"], e["counts"]) - run["val"]).max() < 0.01, (name, file.name)
            clean = by_request(np.where(skip_exam, -np.inf, val), e["fields"], e["counts"])
            hold = np.zeros_like(run["hold"])
            for k in range(3):
                field = np.full(len(t["views"]), np.nan, np.float32)
                field[used] = tables[0].score(model(f"_fold{k}"), used)
                own = t["hold_fold"] == k
                assert np.abs(by_request(field, t["hold_fields"], t["hold_counts"]) - run["hold"])[own].max() < 0.01, (name, file.name, k)
                hold[own] = by_request(np.where(skip_train, -np.inf, field), t["hold_fields"], t["hold_counts"])[own]
            np.savez(home / file.name, **dict(run, val=np.where(attack, clean, run["val"]), hold=hold))
            print(side, name, file.stem, flush=True)


def judge():
    """Every run under the stricter counting; `as_is` repeats the usual counting for the same models."""
    halves = {"select": Referee(), "confirm": Referee(confirm=True)}
    folders = {(side, name): folder for side, name, folder, _ in jobs()}
    clean, as_is = {}, {}
    for key, folder in folders.items():
        files = sorted((HOME / key[0] / key[1]).glob("seed?.npz"))
        clean[key] = [dict(np.load(f)) for f in files]
        as_is[key] = [dict(np.load(folder / f.name)) for f in files]
    best, out = ("cnn", "j2_shape_slide"), {}
    for key in folders:
        row = dict(seeds=len(clean[key]))
        # The confirmation half stays closed for runs that were never candidates.
        for half in ("select", "confirm") if key[1] in ("a3_freq", "n0_start", "j2_shape_slide", "p1_syntax") else ("select",):
            referee = halves[half]
            row[half] = part = {}
            for label, runs in (("clean", clean), ("as_is", as_is)):
                part[label] = mean([referee.report(x) for x in runs[key]])
                if key != best and len(runs[key]) == 3:
                    # Positive: this run is better than the champion.
                    part[label + "_difference"] = diff = referee.compare(runs[key], runs[best])
                    if half == "select":
                        part[label + "_blocked"] = verdict(part[label], mean([referee.report(x) for x in runs[best]]), diff, [1, 2, 3])
        if key[1] in ("a3_freq", "j2_shape_slide"):
            referee, source = halves["select"], halves["select"].h["source"]
            for label, runs in (("as_is", as_is), ("clean", clean)):
                hit = np.array([referee.hits(x, 0.005, None)[1] for x in runs[key]])
                row["source_" + label] = {str(s): np.round(100 * hit[:, source == s].mean(1), 1).tolist() for s in np.unique(source)}
        out["/".join(key)] = row
        text = [f"{'/'.join(key):28s} {row['seeds']}"]
        for half in ("select", "confirm"):
            for label in ("as_is", "clean"):
                if half in row:
                    r, d = row[half][label], row[half].get(label + "_difference")
                    text.append(f"{half} {label} {r['score']:.2f}/{r['caps']['10']:.2f}" + (f" {d['delta']:+.2f} {d['ci95']}" if d else ""))
        print(" | ".join(text), flush=True)
    (HOME / "credit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "train":
        recipe = Recipe(**json.loads(CHAMPION.read_text())["recipe"])
        data = None
        for seed in map(int, rest or "123"):
            _, data = run_seed("a3_freq", recipe, seed, data, HOME / "runs")
    elif what == "score":
        score(*map(int, rest))
    else:
        assert what == "judge", what
        judge()
