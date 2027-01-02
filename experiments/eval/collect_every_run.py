"""Score every run of the four paths again, seed by seed, with one referee. Writes `reports/waf_attack_every_run_v1.json`.

    collect_every_run.py

`build_bilingual_tables.py` turns the result into `docs/data/*.md`. Nothing here chooses a recipe and the confirmation half stays closed.
"""
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import paths  # noqa: F401
from eval_transformer_close import PATHS
from paths import WORK
from student_model import BUDGETS, CLASSES, REPEATS, Referee, by_request
from train_student import data_id, mean

REPORT = HERE.parents[1] / "reports/waf_attack_every_run_v1.json"
NAMES = "sql lookup path xss shell template nosql ssrf xml deser ldap xpath code".split()
FOLDERS = {p: PATHS[p] for p in PATHS} | {"distill": (WORK / "distill/runs", PATHS["student"][1])}
ARRAYS = "val", "val_long", "val_fold", "hold", "key", "moved", "field_moved"
# The field model under each whole-request model.
BASE = {"g1_request": "e1_base", "w1_request": "j2_shape_slide"} | dict.fromkeys(("r1_request", "r1_request_b", "r2_move", "r3_blind_move", "r4_move9"), "a3_again")
EPOCH = re.compile(r"^(?:\d\d:\d\d:\d\d )?(\S+) seed (\d) fold (None|\d) epoch (\d+) rows (\d+) loss ([\d.]+)", re.M)
DONE = re.compile(r"^(?:\d\d:\d\d:\d\d )?(\S+) seed (\d) finished in (\d+) s", re.M)


def reigning(path, name):
    """The champion a run had to beat. A path's ledger keeps only the comparisons that were run through `train_student.py`."""
    if path == "distill":
        return "t2_pad3"
    first = re.match("[a-z]+", name)[0]
    if path == "student":
        return "t2_pad3" if name == "u1_k2data" else "s0_start" if name in ("a1_all_benign", "a2_hard", "a3_freq", "a4_augment", "a5_hard40") else "a3_freq"
    if path == "cnn":
        return "n0_start" if name == "n1_feed" else "n1_feed" if first in "cghij" else "j2_shape_slide"
    if name == "f1_pre6" or first in "hijkl" or (first == "g" and name != "g1_mix"):
        return "g1_mix"
    return {"t": "t0_start", "d": "t3_fold", "e": "t3_fold", "f": "d1_long6", "g": "d1_long6"}.get(first, "k2_splicehard")


def load(path, name):
    folder, _ = FOLDERS[path]
    out = {}
    for file in sorted((folder / name).glob("seed?.npz")):
        with np.load(file) as f:
            assert str(f["data_id"]) == data_id()
            out[int(file.stem[-1])] = {k: f[k] for k in ARRAYS if k in f.files}
    if name in BASE and "key" not in out[1]:  # a request score never repeats, so the field score has to tell which requests repeat a value
        out[1]["key"] = load(path, BASE[name])[1]["val"]
    return out


def recipe(path, name):
    """Options added after a run keep the default, which is what the run did."""
    folder, kind = FOLDERS[path]
    file = next((folder / name).glob("seed?.npz"))
    with np.load(file) as f:
        return kind().dump() | json.loads(str(f["recipe"]))


def training():
    """Loss of every epoch and the time of every seed, as far as the logs were kept. Runs under the stricter data rules are left out."""
    loss, seconds = {}, {}
    for path in FOLDERS:
        for file in sorted([*(WORK / path).glob("*.log"), *(WORK / path / "logs").glob("*.log")], key=lambda f: f.stat().st_mtime):
            if "strict" in file.name:
                continue
            text = file.read_text(errors="ignore")
            for name, seed, fold, epoch, rows, value in EPOCH.findall(text):
                run = loss.setdefault(f"{path}:{name}", {}).setdefault(seed, {}).setdefault("all" if fold == "None" else f"without group {int(fold) + 1}", {})
                run[int(epoch)] = float(value)
            for name, seed, s in DONE.findall(text):
                seconds.setdefault(f"{path}:{name}", {})[seed] = int(s)
    flat = {r: {s: {f: [x[e] for e in sorted(x)] for f, x in folds.items()} for s, folds in seeds.items()} for r, seeds in loss.items()}
    return flat, seconds


def one(job):
    path, name, moved = job
    referee = Referee()
    new = load(path, name)
    extra = {}
    if name in BASE:
        base = load(path, BASE[name])
        if moved:
            base = {s: dict(base[s], hold=x["field_moved"]) for s, x in new.items()}
            new = {s: dict(x, hold=x["moved"]) for s, x in new.items()}
        diff, old = referee.compare(list(new.values()), [base[s] for s in new]), mean([referee.report(base[s]) for s in new])
        extra = dict(field_model=dict(name=BASE[name], score=old["score"], caps=old["caps"], gain_same_seeds=diff["delta"], ci95=diff["ci95"]))
    against = reigning(path, name)
    seeds = {s: referee.report(x) for s, x in new.items()}
    row = dict(path=path, name=name, judged="held-out attacks moved into real benign requests" if moved else "as is", seeds=seeds, mean=mean(list(seeds.values()))) | extra
    whole = recipe(path, name)
    if name == against or name.endswith("_start"):
        return row | dict(recipe=whole)
    home = path if path != "distill" else "student"
    base, old = recipe(home, against), load(home, against)
    diff = referee.compare(list(new.values()), [old[s] for s in new])
    over = mean([referee.report(x) for x in old.values()])["caps"][str(REPEATS)]
    return row | dict(against=against, changes={k: v for k, v in whole.items() if v != base.get(k)}, difference=dict(
        same_seeds=diff["delta"], per_seed=diff["per_seed"], ci95=diff["ci95"], every_request_ci95=diff["strict_ci95"],
        to_champion_average=round(row["mean"]["caps"][str(REPEATS)] - over, 3)))


def exam():
    """How many requests and attacks each percentage stands for."""
    r = Referee()
    bits = lambda mask: dict(zip(NAMES, (mask[:, None] >> np.arange(CLASSES) & 1).sum(0).tolist()))
    source = r.e["source"]
    return dict(
        selection=dict(benign=len(r.benign), benign_long=int((r.e["longest"][r.benign] > 512).sum()), attack=len(r.attack), attack_long=int((r.e["target"][r.attack] > 512).sum()),
                       by_class=bits(r.e["mask"][r.attack]), benign_sources=dict(zip(*[x.tolist() for x in np.unique(source[r.benign], return_counts=True)]))),
        held_out=dict(attack=len(r.h["mask"]), attack_long=int((r.h["target"] > 512).sum()), by_class=bits(r.h["mask"]),
                      sources=dict(zip(*[x.tolist() for x in np.unique(r.h["source"], return_counts=True)])),
                      groups={str(k + 1): sorted(set(r.h["source"][r.h["fold"] == k].tolist())) for k in range(3)}))


def teachers():
    """One seed, the selection half and the first group of held-out sources, a value counts at most 10 times, as in `waf_attack_final_v1.json`."""
    r, out = Referee(), {}
    first = r.h["fold"] == 0
    weight = r.class_weight(r.h["mask"][first])
    small = load("transformer", "k2_splicehard")
    runs = {"k2_splicehard": [(x["val"], x["val_long"], x["val_fold"][0], x["hold"]) for x in small.values()]}
    for name, file in {"deberta-v3-xsmall": "deberta_partial", "deberta-v3-base": "deberta_base_partial"}.items():
        with np.load(WORK / f"distill/{file}.npz") as f:
            hold = np.full(len(first), np.nan, np.float32)
            hold[first] = f["hold0"] if len(f["hold0"]) == first.sum() else f["hold0"][first]
            runs[name] = [(f["seed1"], f["seed1_long"], f["seed1_fold0"], hold)]
    long_benign, long = r.e["longest"][r.benign] > 512, r.e["target"][r.attack] > 512
    for name, seeds in runs.items():
        out[name] = dict(seeds=len(seeds))
        for b in BUDGETS:
            rows = []
            for val, val_long, fold, hold in seeds:
                cut, cut_fold = r.cutoff(val[r.benign], b), r.cutoff(fold[r.benign], b)
                seen, found = val[r.attack] > cut, hold[first] > cut_fold
                select, group = 100 * r.weight[0].T @ seen, 100 * weight.T @ found
                rows.append(dict(select_macro=select.mean(), group1_macro=group.mean(), select_class=select, group1_class=group,
                                 long_miss=100 * (~seen[long]).mean(), group1_long_miss=100 * (~found[r.h["target"][first] > 512]).mean(),
                                 long_benign_alarm=100 * (val_long[r.benign] > cut)[long_benign].mean()))
            out[name][str(b)] = {k: np.round(np.mean([x[k] for x in rows], 0), 2).tolist() for k in rows[0]}
    return out


def teachers_before():
    """Detection of the selection half before and after the teacher got the feed of the small models. Every request counts."""
    r, out = Referee(), {}
    with np.load(WORK / "student/exam.npz") as f:
        fields, counts = f["fields"], f["counts"]
    old = np.load(WORK / "distill/old_deberta_exam.npy").mean(0)  # two seeds averaged, one score per value
    runs = {"deberta-v3-xsmall, one field of each benign request": [by_request(old, fields, counts)], "t2_pad3": [x["val"] for x in load("student", "t2_pad3").values()]}
    for name, file in {"deberta-v3-xsmall": "deberta_partial", "deberta-v3-base": "deberta_base_partial"}.items():
        with np.load(WORK / f"distill/{file}.npz") as f:
            runs[name] = [f["seed1"]]
    for name, seeds in runs.items():
        out[name] = {str(b): round(float(np.mean([100 * (r.weight[0].T @ (val[r.attack] > r.cutoff(val[r.benign], b, None))).mean() for val in seeds])), 2) for b in BUDGETS}
    return out


def pilots():
    """The small experiments before the four paths: all classes with 512-byte windows, then Shell alone. They have their own exam and referee."""
    old = json.loads((WORK / "input512/report.json").read_text())
    rows = []
    for name, c in old["conditions"].items():
        for budget in map(str, BUDGETS):
            pct = lambda x: [round(100 * k / x["n"], 3) for k in x["counts"]]
            b = c[budget]
            rows.append(dict(name=name, seeds=c["seeds"], budget=budget, recall=pct(b["attacks"]), fpr=pct(b["benign"]), unseen=pct(b["new_source"]), novel=pct(b["novel"]),
                             long_miss=pct(b["over_512"]["long_target_misses"]), cpu_p50_ms=round(c["cpu"]["request"]["p50_us"] / 1000, 3), cpu_p95_ms=round(c["cpu"]["request"]["p95_us"] / 1000, 3)))
    aligned = {name: {k: [round(v, 2) for v in c["0.005"]["retrospective_roc_interpolated"][k]["per_seed"]] for k in ("attacks", "new_source", "novel")} for name, c in old["conditions"].items()}
    out = dict(input512=dict(rows=rows, paired_at_0_5=old["paired"], aligned_at_0_5=aligned))
    number = lambda x: round(float(x), 4) if re.fullmatch(r"-?[\d.]+(e-?\d+)?", x) else x or None
    for name in "pilot", "full", "train", "ablate", "cascade":
        with open(WORK / f"shell{name}/comparison.csv") as f:
            out["shell_" + name] = dict(rows=[{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)])
    out["shell_train"]["paired_at_0_5"] = json.loads((WORK / "shelltrain/report.json").read_text())["paired_95_pp_recalibrated"]
    out["shell_ablate"]["paired_at_0_5"] = json.loads((WORK / "shellablate/report.json").read_text())["paired"]
    return out


def check(rows):
    """The ledgers were written while the runs finished. A second count has to agree with them."""
    table, same = {(r["path"], r["name"], r["judged"] == "as is"): r for r in rows}, 0
    for path in FOLDERS:
        for line in (WORK / path / "ledger.jsonl").read_text().splitlines():
            old = json.loads(line)
            row = table.get((path, old["name"], old["action"] != "request"))
            if not row or "result" not in old or old["data"] != data_id() or [int(s) for s in row["seeds"]] != old["seeds"]:
                continue
            assert abs(row["mean"]["score"] - old["result"]["score"]) < 0.002, (path, old["name"])
            assert abs(row["mean"]["caps"]["10"] - old["result"]["caps"]["10"]) < 0.002, (path, old["name"])
            if row.get("against") == old["against"]:
                assert abs(row["difference"]["same_seeds"] - old["difference"]["delta"]) < 0.002, (path, old["name"])
                same += 1
    for path in ("student", "cnn", "transformer"):
        for old in json.loads((REPORT.parent / f"waf_attack_{path}_path_v1.json").read_text())["trials"]:
            row = table.get((path, old["name"], False)) or table.get((path, old["name"], True))  # whole requests are reported as moved
            if row and [int(s) for s in row["seeds"]] == old["seeds"]:
                assert abs(row["mean"]["score"] - old["score"]) < 0.006, (path, old["name"], row["mean"]["score"], old["score"])
                same += 1
    print(same, "comparisons agree with the ledgers and the path reports")


def main():
    jobs, unfinished = [], []
    for path, (folder, _) in FOLDERS.items():
        for p in sorted(folder.iterdir()):
            files = sorted(p.glob("seed?.npz"))
            if not files:
                unfinished.append(f"{path}:{p.name}")
            elif not (path == "distill" and p.name == "t2_pad3"):  # a link to the Student champion
                with np.load(files[0]) as f:
                    jobs += [(path, p.name, False)] + [(path, p.name, True)] * ("moved" in f.files)
    with Pool(12) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    check(rows)
    loss, seconds = training()
    for r in rows:
        key = f"{r['path']}:{r['name']}"
        r |= dict(loss=loss.get(key), seconds=seconds.get(key))
        file = WORK / "hide" / f"{r['path']}.{r['name']}.json"
        if file.exists() and r["judged"] == "as is":
            r["hidden_in_padding"] = {b: {k: round(v, 2) for k, v in d.items()} for b, d in json.loads(file.read_text())["mean"].items()}
    doc = dict(model_family="waf_attack", artifact="every_run", version=1, dataset_snapshot_id="20261231_v3.4", data=data_id(),
               metric="Percent. score: mean of select_macro and holdout_macro at 0.1% and 0.5% of benign requests alarmed, every request counts. caps: the same when one value "
                      "counts at most that many times. difference: caps 10, this run minus the champion of its time. select_class and holdout_class follow `classes`.",
               classes=NAMES, exam=exam(), unfinished={k: dict(loss=loss.get(k)) for k in unfinished}, teachers=dict(scores=teachers(), select_macro_every_request=teachers_before(), loss={
                   k.split(":")[1]: v for k, v in loss.items() if k.startswith("distill:deberta")}), pilots=pilots())
    text = json.dumps(doc, indent=1, ensure_ascii=False)[:-2]
    REPORT.write_text(text + ',\n "runs": [\n' + ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows) + "\n ]\n}\n")
    print(len(rows), "rows,", sum(len(r["seeds"]) for r in rows), "seeds")


if __name__ == "__main__":
    main()
