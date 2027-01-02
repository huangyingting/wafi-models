"""The closing looks of the Transformer path. `student:NAME` and `cnn:NAME` name runs of the other paths.

    eval_transformer_close.py confirm CHAMPION cnn:j2_shape_slide [OTHER ...]    one look at the confirmation half, compared with the second name
    eval_transformer_close.py external RUN ...                                   external suites, never used to choose
    eval_transformer_close.py credit RUN RUN ...                                 is an attack caught for its payload? See `experiments/cnn/eval_cnn_strict_credit.py`
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from transformer_model import OUT, TransformerRecipe
from cnn_model import OUT as CNN
from cnn_model import CnnRecipe
from paths import OUT as SHARED
from student_model import Recipe

PATHS = {"student": (SHARED / "runs", Recipe), "cnn": (CNN / "runs", CnnRecipe), "transformer": (OUT / "runs", TransformerRecipe)}


def find(name):
    side, _, run = name.rpartition(":")
    return run, *PATHS[side or "transformer"]


def recount(names):
    """Selection half under both ways of counting; each run against the first. `as_is` is the usual counting."""
    import eval_cnn_strict_credit as credit
    import numpy as np
    from student_model import Referee
    from train_student import mean

    runs = [(name.rpartition(":")[0] or "transformer", *find(name)) for name in names]
    credit.HOME = OUT / "credit"
    credit.jobs = lambda: ((side, run, folder / run, kind) for side, run, folder, kind in runs)
    credit.score()
    referee, doc = Referee(), {}
    for label, root in (("as_is", None), ("clean", credit.HOME)):
        seeds = {}
        for side, run, folder, _ in runs:
            files = sorted((folder / run).glob("seed?.npz"))
            seeds[f"{side}:{run}"] = [dict(np.load(f if root is None else root / side / run / f.name)) for f in files]
        first = next(iter(seeds))
        for name, x in seeds.items():
            part = doc.setdefault(name, {})[label] = mean([referee.report(s) for s in x])
            text = f"{label:6s} {name:30s} {part['score']:.2f} capped {part['caps']['10']:.2f}"
            if name != first:
                part["first_minus_this"] = d = referee.compare(seeds[first], x)
                text += f" | {first} minus this {d['delta']:+.2f} {d['ci95']}"
            print(text, flush=True)
    (OUT / "credit.json").write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    what = sys.argv.pop(1)
    if what == "confirm":
        from eval_student_confirm import main

        main(find, OUT)
    elif what == "external":
        from eval_student_external import main

        main(find, OUT)
    else:
        assert what == "credit", what
        recount(sys.argv[1:])
