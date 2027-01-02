"""Collect the closing numbers of the CNN path into `reports/waf_attack_cnn_path_v1.json`. Needs every run, `eval_cnn_close.py`, `eval_cnn_waf_replay.py`, `build_strict_no_overlap.py` and `eval_cnn_strict_credit.py` output.

    report_cnn.py

Nothing here chooses a recipe. `cpu.json` holds the printed output of `bench_cnn_cpu.py`.
"""
import json
from multiprocessing import Pool
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import OUT, CnnRecipe
import student_model
from paths import OUT as SHARED
from paths import WORK
from student_model import BUDGETS, Referee
from train_student import data_id, mean

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "reports/waf_attack_cnn_path_v1.json"
STRICT = WORK / "strict"
STUDENT, START = "a3_freq", "n0_start"
CHAMPION = json.loads((HERE / "champion.json").read_text())
TOP = CHAMPION["name"]
KEEP = ("select_macro", "holdout_macro", "detected", "new_source", "long_miss", "hold_long_miss", "long_benign_alarm", "alarm", "select_class", "holdout_class")


def runs_of(name, root=None):
    student = name == STUDENT
    folder = (root / ("student" if student else "cnn") if root else SHARED if student else OUT) / "runs"
    out = {}
    for path in sorted((folder / name).glob("seed?.npz")):
        with np.load(path) as f:
            assert root or str(f["data_id"]) == data_id()
            out[int(path.stem[-1])] = {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
    return out


def brief(report):
    return dict(score=report["score"], score_capped_10=report["caps"]["10"], **{str(b): {k: report[str(b)][k] for k in KEEP} for b in BUDGETS})


def by_budget(referee, new, old):
    """`Referee.compare` with one budget at a time."""
    out = {}
    try:
        for b in BUDGETS:
            student_model.BUDGETS = (b,)
            out[str(b)] = {k: v for k, v in referee.compare(new, old).items() if k != "strict_ci95"}
    finally:
        student_model.BUDGETS = BUDGETS
    return out


def trial(name):
    referee, new, top = Referee(), runs_of(name), runs_of(TOP)
    with np.load(OUT / "runs" / name / "seed1.npz") as f:
        recipe = CnnRecipe(**json.loads(str(f["recipe"]))).dump()
    result = mean([referee.report(x) for x in new.values()])
    row = dict(name=name, seeds=sorted(new), changes_to_champion={k: v for k, v in recipe.items() if v != CHAMPION["recipe"].get(k)}, score=result["score"],
               score_capped_10=result["caps"]["10"], **{f"{k}_at_{b}": result[b][k] for b in ("0.001", "0.005") for k in ("long_miss", "hold_long_miss", "long_benign_alarm")})
    if name != TOP:
        diff = referee.compare(list(new.values()), [top[s] for s in new])
        row["capped_gain_on_champion"] = [diff["delta"], *diff["ci95"]]
    return row


def with_waf(referee):
    """What is left of the attacks that the deployed rules miss."""
    with np.load(OUT / "waf_wafi-crs+semantic.npz") as f:
        assert (f["uid"] == referee.e["uid"]).all()
        stopped = f["blocked"] | f["refused"]
    attack, benign, weight = referee.attack, referee.benign, referee.weight[0]
    missed, long = ~stopped[attack], referee.e["target"][attack] > 512
    out = dict(attacks=len(attack), waf_missed=int(missed.sum()), waf_macro=round(100 * float((weight.T @ ~missed).mean()), 2),
               waf_alarm=round(100 * float(stopped[benign].mean()), 3), long_attacks=int(long.sum()), waf_missed_long=int((missed & long).sum()))
    for name in (START, STUDENT, TOP):
        for b in BUDGETS:
            rows = []
            for x in runs_of(name).values():
                cut = referee.cutoff(x["val"][benign], b, None)
                seen = x["val"][attack] > cut
                rows.append([(missed & ~seen).sum(), (missed & ~seen & long).sum(), 100 * (weight.T @ (~missed | seen)).mean(),
                             100 * ((x["val"][benign] > cut) & ~stopped[benign]).mean()])
            out[f"{name} {b}"] = np.mean(rows, 0).round(3).tolist()
    return out


def credit():
    rows = json.loads((OUT / "credit/credit.json").read_text())
    score = lambda r: [r["score"], r["caps"]["10"]]
    out = dict(note="Attacks caught only through a field that normal requests carry too are misses. Columns: composite, capped at 10. "
                    "The Student champion was trained again with its own recipe to have its models. Differences are run minus champion, capped at 10. "
                    "by_source: detection of the source holdout at 0.5% per seed.")
    for half in ("select", "confirm"):
        out[half] = {n: {k: score(v) for k, v in r[half].items() if k in ("as_is", "clean")}
                     | {k: {x: v[x] for x in ("delta", "per_seed", "ci95")} for k, v in r[half].items() if k.endswith("_difference")}
                     for n, r in rows.items() if half in r}
    out["by_source"] = {n: {k.removeprefix("source_"): v for k, v in r.items() if k.startswith("source_")} for n, r in rows.items() if "source_clean" in r}
    return out


def main():
    half, final = Referee(), Referee(confirm=True)
    shown = (START, STUDENT, "n1_feed", TOP, "p1_syntax")
    read = lambda path: {k.removeprefix("student:"): v for k, v in json.loads(path.read_text()).items()}
    confirm, strict_confirm, strict_select = read(OUT / "confirm.json"), read(STRICT / "cnn/confirm.json"), read(STRICT / "cnn/selection.json")
    cpu = json.loads((OUT / "cpu.json").read_text())
    pair = lambda root=None: [list(runs_of(n, root).values()) for n in (TOP, STUDENT)]
    gap = lambda d: {k: d[k] for k in ("delta", "per_seed", "ci95")}
    doc = dict(model_family="waf_attack", artifact="cnn_path", version=1, dataset_snapshot_id="20261231_v3.4", data=data_id(),
               metric="Same as the Student path report: mean of four 13-class macro detection rates, selection half and held-out sources, at 0.1% and 0.5% of benign requests.",
               champion=CHAMPION, selection_half={n: brief(mean([half.report(x) for x in runs_of(n).values()])) for n in shown})
    doc["confirmation_half"] = dict(
        note="Looked at once, after record 2 on the issue fixed the champion. p1_syntax is for reference and was not chosen from it.",
        **{n: brief(confirm[n]) | dict(cutoff_from_selection_half=dict(columns=["macro", "detected", "long_miss", "alarm"], **confirm[n]["fixed"]))
           for n in (START, STUDENT, TOP, "p1_syntax")})
    doc["without_benign_values_shared_with_validation"] = dict(
        note="No benign value seen in validation trains. Every recipe here was trained again, Student included, so its figures differ a little from the Student report.",
        selection={n: brief(strict_select[n]) for n in (START, STUDENT, TOP)}, confirmation={n: brief(strict_confirm[n]) for n in (START, STUDENT, TOP)})
    doc["exams"] = dict(
        selection_half={n: doc["selection_half"][n]["score"] for n in (START, STUDENT, TOP)}, confirmation_half={n: confirm[n]["score"] for n in (START, STUDENT, TOP)},
        selection_strict={n: strict_select[n]["score"] for n in (START, STUDENT, TOP)}, confirmation_strict={n: strict_confirm[n]["score"] for n in (START, STUDENT, TOP)})
    doc["gain_on_student_capped_10"] = dict(
        note="Champion minus a3_freq, whole sites resampled 200 times. by_budget was worked out after the look at the confirmation half.",
        selection_half=gap(half.compare(*pair())) | dict(by_budget=by_budget(half, *pair())),
        confirmation_half=gap(confirm["difference"]) | dict(by_budget=by_budget(final, *pair())),
        selection_strict=gap(strict_select["difference"]) | dict(by_budget=by_budget(half, *pair(STRICT))),
        confirmation_strict=gap(strict_confirm["difference"]) | dict(by_budget=by_budget(final, *pair(STRICT))))
    doc["external"] = dict(
        note="Evaluation only. Columns: detected, alarm, detected with the WAF, alarm with the WAF. WAF verdicts are from the snapshot 20261230_v2.1 replay. Key: run and budget.",
        **json.loads((OUT / "external.json").read_text()))
    doc["with_waf"] = dict(note="Current gateway, CRS and semantic engine, replayed on our validation requests. Per run and budget: attacks still missed, long ones among them, "
                           "13-class macro detection together, extra benign requests alarmed in percent.", selection_half=with_waf(half), confirmation_half=with_waf(final))
    doc["cpu_ms"] = dict(note="One thread, 1000 benign requests: cutting, hashing, folding and the model. Parsing and decoding are not included. Not comparable with the milliseconds "
                         "of the Student report, which timed it with other code.", columns=["p50", "p95"], **{n: v[:2] for n, v in cpu.items()},
                         ratio_to_start={n: v[2:] for n, v in cpu.items()})
    names = sorted(p.name for p in (OUT / "runs").iterdir() if p.name != "w1_request")
    with Pool(12) as pool:
        doc["trials"] = pool.map(trial, names, chunksize=1)
    doc["trials"].append(dict(name="w1_request", seeds=[1], note="Whole-request stage on j2_shape_slide. Held-out attacks moved into real benign requests.", score=93.11,
                              score_capped_10=94.26, gain_on_base_moved_the_same_way=-0.003, **{"long_benign_alarm_at_0.005": 0.558}))
    doc["harmless_fields_do_not_count"] = credit()
    REPORT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
