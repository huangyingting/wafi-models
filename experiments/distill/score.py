"""Teacher scores of every training value, padded copy and mixed value.

    score.py NAME MIXED path:recipe ...      MIXED: mixed or mixed_padded; paths: student, cnn, transformer, distill (DeBERTa)

Row 0 comes from models trained on everything, rows 1 to 3 from models that never saw source group 0 to 2. Scores are averaged over
the seeds of a recipe, then over recipes. Prints the exam report of that average: how good the teacher itself is.
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ("student", "cnn", "transformer")]  # every path has a `run`
import numpy as np
import torch
from safetensors.torch import load_file

from run import show  # before the other paths change the order

from transformer import OUT as TRANSFORMER
from transformer import TransformerRecipe

from cnn import OUT as CNN
from cnn import CnnRecipe
from common import OUT as SHARED
from deberta import OUT, TeacherRecipe
from lib import DEVICE, Recipe, Referee

PATHS = {"student": (Recipe, SHARED / "runs"), "cnn": (CnnRecipe, CNN / "runs"),
         "transformer": (TransformerRecipe, TRANSFORMER / "runs"), "distill": (TeacherRecipe, OUT / "teachers")}
MODELS = "", "_fold0", "_fold1", "_fold2"
EXAMS = "val", "val_long", "val_fold", "hold"


def main(name, mixed, *members):
    torch.set_num_threads(4)
    with np.load(SHARED / "train.npz") as f:
        n = len(f["views"])
        data, lengths = f["data"], f["lengths"]
    with np.load(OUT / (mixed + ".npz")) as f:
        data = np.concatenate([data[: lengths[:n].sum()], f["data"]])
        lengths = np.concatenate([lengths[:n], f["lengths"]])
    total, exams = 0, []
    for member in members:
        path, recipe = member.split(":")
        kind, folder = PATHS[path]
        files = sorted((folder / recipe).glob("seed?.npz"))
        assert files, member
        table, seeds = None, []
        for file in files:
            start = time.monotonic()
            with np.load(file) as f:
                r = kind(**json.loads(str(f["recipe"])))
                seeds.append({k: f[k].astype(float) for k in EXAMS})
            if table is None:
                table = r.table(data, lengths, np.zeros(len(lengths), np.int64))
            rows = []
            for tag in MODELS:
                model = r.model().to(DEVICE)
                model.load_state_dict(load_file(file.with_name(file.stem + tag + ".safetensors")))
                rows.append(table.score(model, np.arange(len(lengths))))
            total = total + np.stack(rows) / len(files) / len(members)
            print(member, file.stem, round(time.monotonic() - start), "s", flush=True)
        exams.append({k: np.mean([s[k] for s in seeds], 0) for k in EXAMS})
        del table
        torch.cuda.empty_cache()
    (OUT / "scores").mkdir(exist_ok=True)
    np.save(OUT / "scores" / (name + ".npy"), total.astype(np.float32))
    show(name, Referee().report({k: np.mean([x[k] for x in exams], 0) for k in EXAMS}))


if __name__ == "__main__":
    main(*sys.argv[1:])
