"""Train a DeBERTa teacher on everything and once without each group of sources, then show it to the referee.

    train_deberta_teacher.py NAME key=value ... [--seed 1]

A student that is tested on a group of sources may only learn from a teacher that never saw that group either.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from deberta_teacher_model import OUT, TeacherRecipe
from student_model import Referee
from train_student import run_seed, show

TEACHERS = OUT / "teachers"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("changes", nargs="*")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_intermixed_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    kinds = TeacherRecipe().dump()
    cast = lambda k, v: v == "true" if isinstance(kinds[k], bool) else type(kinds[k])(v)
    recipe = TeacherRecipe(**{k: cast(k, v) for k, v in (c.split("=", 1) for c in a.changes)})
    scores, _ = run_seed(a.name, recipe, a.seed, None, TEACHERS)
    show(a.name, Referee().report(scores))


if __name__ == "__main__":
    main()
