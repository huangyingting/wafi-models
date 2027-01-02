"""Compare a request stage with the champion over three seeds, and promote it with --promote.

    eval_student_request_stage.py NAME [--promote]

Held-out attacks of the request stage are judged inside benign requests, which takes away what it gains from knowing the
source of a request. The champion keeps its own held-out scores, so the comparison leans towards the champion.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from student_model import Referee
from train_student import CHAMPION, LEDGER, RUNS, data_id, mean, show, verdict


def load(name, seed, runs=RUNS):
    with np.load(runs / name / f"seed{seed}.npz") as f:
        assert str(f["data_id"]) == data_id()
        return {k: f[k] for k in f.files if k != "data_id"}


def main(champion=CHAMPION, ledger=LEDGER, runs=RUNS):
    name = sys.argv[1]
    doc = json.loads(champion.read_text())
    referee, seeds = Referee(), [1, 2, 3]
    old = [load(doc["name"], s, runs) for s in seeds]
    if "moved" in old[0]:
        old = [dict(x, hold=x["moved"]) for x in old]
    raw = [load(name, s, runs) for s in seeds]
    new = [dict(x, hold=x["moved"]) for x in raw]
    base, result = mean([referee.report(x) for x in old]), mean([referee.report(x) for x in new])
    show(doc["name"], base)
    show(name + " as is", mean([referee.report(x) for x in raw]))
    show(name + " moved", result)
    diff = referee.compare(new, old)
    why = verdict(result, base, diff, seeds)
    print("difference", diff, "| replace champion:", "yes" if not why else "no, " + "; ".join(why))
    recipe = json.loads(str(raw[0]["recipe"]))
    with ledger.open("a") as f:
        f.write(json.dumps(dict(time=time.strftime("%F %T"), action="request", name=name, against=doc["name"], changes=recipe, why="Judge whole requests",
                                seeds=seeds, difference=diff, blocked=why, result=result, data=data_id())) + "\n")
    if "--promote" in sys.argv:
        assert not why, why
        champion.write_text(json.dumps(dict(name=name, replaces=doc["name"], recipe=recipe, score=result["score"]), indent=2) + "\n")
        print("new champion", name)


if __name__ == "__main__":
    main()
