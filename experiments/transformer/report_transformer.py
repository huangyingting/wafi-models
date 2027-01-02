"""Collect the closing numbers of the Transformer path into `reports/waf_attack_transformer_path_v1.json`. Needs every run, `eval_padding_evasion.py` and `eval_transformer_close.py` output.

    report_transformer.py

Nothing here chooses a recipe. `cpu.json` holds the printed output of `bench_transformer_cpu.py`. What a run adds to the deployed WAF is left for after the four paths.
"""
import json
from multiprocessing import Pool
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from eval_transformer_close import find
from transformer_model import OUT, TransformerRecipe
from paths import WORK
from student_model import Referee
from train_student import data_id, mean

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "reports/waf_attack_transformer_path_v1.json"
CHAMPION = json.loads((HERE / "champion.json").read_text())
TOP, CNN, STUDENT = CHAMPION["name"], "cnn:j2_shape_slide", "student:t2_pad3"
START, BEFORE = "t0_start", "g1_mix"
SHOWN = START, STUDENT, CNN, BEFORE, TOP
ABLATION = "x1_noinit", "x2_nosplice", "x3_nohard"
SHAPES = "n1_l3", "n2_l4", "n3_h8", "n4_l4h8"  # more layers, more heads
HIDDEN = "attack/alone/0", "trained", "new", "worst", "benign", "padding/every byte/0"

import report_cnn as cnn


def runs_of(name, root=None):
    run, folder, _ = find(name)
    folder = root / folder.relative_to(WORK) if root else folder
    out = {}
    for path in sorted((folder / run).glob("seed?.npz")):
        with np.load(path) as f:
            assert root or str(f["data_id"]) == data_id()
            out[int(path.stem[-1])] = {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
    return out


def trial(name):
    referee, new, top = Referee(), runs_of(name), runs_of(TOP)
    with np.load(OUT / "runs" / name / "seed1.npz") as f:
        recipe = TransformerRecipe(**json.loads(str(f["recipe"]))).dump()
    result = mean([referee.report(x) for x in new.values()])
    row = dict(name=name, seeds=sorted(new), changes_to_champion={k: v for k, v in recipe.items() if v != CHAMPION["recipe"].get(k)}, score=result["score"],
               score_capped_10=result["caps"]["10"], **{f"{k}_at_{b}": result[b][k] for b in ("0.001", "0.005") for k in ("long_miss", "hold_long_miss", "long_benign_alarm")})
    if name != TOP:
        diff = referee.compare(list(new.values()), [top[s] for s in new])
        row["capped_gain_on_champion"] = [diff["delta"], *diff["ci95"]]
    return row


def hidden():
    out = {}
    for path in sorted((WORK / "hide").glob("*.json")):
        doc = json.loads(path.read_text())
        out[path.stem.replace(".", ":", 1)] = dict(seeds=len(doc["seeds"]), **{b: {k: round(v[k], 2) for k in HIDDEN} for b, v in doc["mean"].items()})
    return out


def gaps(referee, names, root=None):
    top = list(runs_of(TOP, root).values())
    out = {}
    for name in names:
        old = list(runs_of(name, root).values())
        whole = referee.compare(top, old)
        out[name] = {k: whole[k] for k in ("delta", "per_seed", "ci95")} | dict(by_budget=cnn.by_budget(referee, top, old))
    return out


def shapes(referee, reps=2000):
    """More layers or heads. Two champions averaged cost about as much CPU as the largest shape, so they show what that CPU buys anyway."""
    rng = np.random.default_rng(11)
    draw = lambda n: rng.multinomial(n, np.full(n, 1 / n), reps).astype(np.float32)
    draws = draw(referee.bg.max() + 1), draw(referee.ag[0].max() + 1), draw(referee.ag[1].max() + 1)
    runs = {n: list(runs_of(n).values()) for n in (TOP, *SHAPES)}
    a, b, c = runs[TOP]
    runs["two champions averaged"] = [{k: (x[k] + y[k]) / 2 for k in x} for x, y in ((a, b), (b, c), (a, c))]
    pairs = [(n, TOP) for n in runs if n != TOP] + [("n4_l4h8", "n2_l4"), ("n4_l4h8", "n3_h8"), ("n4_l4h8", "two champions averaged")]
    parts = {n: np.array([referee.parts(x, draws, 10) for x in v]) for n, v in runs.items()}
    score = {n: np.array([referee.figures(x, 10)["score"] for x in v]) for n, v in runs.items()}
    seeds, out = rng.integers(0, 3, (reps, 3)), {}
    for new, old in pairs:
        gap, point = parts[new] - parts[old], score[new] - score[old]
        between = lambda v, level: np.percentile(v, [50 - level / 2, 50 + level / 2]).round(2).tolist()
        out[f"{new} minus {old}"] = dict(
            delta=round(float(point.mean()), 2), per_seed=point.round(2).tolist(), ci95=between(gap.mean(0), 95), ci98_75=between(gap.mean(0), 98.75),
            ci95_seeds_drawn_too=between(gap[seeds, np.arange(reps)[:, None]].mean(1), 95))
    return out


def main():
    half, final, strict = Referee(), Referee(confirm=True), WORK / "strict"
    confirm = json.loads((OUT / "confirm.json").read_text())
    table = lambda referee, names, root=None: {n: cnn.brief(mean([referee.report(x) for x in runs_of(n, root).values()])) for n in names}
    strict_names = [n for n in (TOP, CNN, "student:a3_freq") if runs_of(n, strict)]
    doc = dict(model_family="waf_attack", artifact="transformer_path", version=1, dataset_snapshot_id="20261231_v3.4", data=data_id(),
               metric="Same as the Student path report. Goal: attacks recognised by the model alone. Differences are champion minus the named run, capped at 10.",
               champion=CHAMPION, selection_half=table(half, SHOWN))
    doc["confirmation_half"] = dict(
        note="Looked at once, after the ablation fixed the champion.",
        **{n: cnn.brief(confirm[n]) | dict(cutoff_from_selection_half=dict(columns=["macro", "detected", "long_miss", "alarm"], **confirm[n]["fixed"]))
           for n in confirm if n != "difference"})
    doc["champion_minus"] = dict(selection_half=gaps(half, SHOWN[:-1]), confirmation_half=gaps(final, [n for n in confirm if n not in (TOP, "difference")]),
                                 selection_strict=gaps(half, strict_names[1:], strict), confirmation_strict=gaps(final, strict_names[1:], strict))
    doc["without_benign_values_shared_with_validation"] = dict(
        note="Trained again without them, pretraining included.", selection=table(half, strict_names, strict), confirmation=table(final, strict_names, strict))
    doc["ablation"] = dict(note="The champion with one of its three changes to g1_mix taken back, three seeds each.", **gaps(half, ABLATION))
    doc["more_layers_or_heads"] = dict(
        note="Capped at 10. ci98_75 corrects for comparing four shapes at once. n2 and n4 were over the CPU limit before training and were run to see the trend.",
        **shapes(half))
    doc["hidden_in_padding"] = dict(note="See hide.py. trained and new: mean detection inside paddings that training uses and does not use. benign: harmless values alarmed once padded.",
                                    **hidden())
    doc["harmless_fields_do_not_count"] = {
        n: {k: dict(score=v["score"], score_capped_10=v["caps"]["10"], first_minus_this=v.get("first_minus_this")) for k, v in r.items()}
        for n, r in json.loads((OUT / "credit.json").read_text()).items()}
    doc["external"] = dict(note="Evaluation only. Columns: detected, alarm, detected with the WAF, alarm with the WAF.", **json.loads((OUT / "external.json").read_text()))
    doc["cpu_ms"] = dict(note="One thread, same code and requests as the CNN path.", columns=["p50", "p95", "p50 to start", "p95 to start"],
                         **json.loads((OUT / "cpu.json").read_text()))
    names = sorted(p.name for p in (OUT / "runs").iterdir() if (p / "seed1.npz").exists())
    with Pool(12) as pool:
        doc["trials"] = pool.map(trial, names, chunksize=1)
    REPORT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
