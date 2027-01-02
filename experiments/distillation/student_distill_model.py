"""The Student trained with a teacher's scores next to the labels. See `score_teacher_targets.py` for the scores and `build_unlabeled_mixtures.py` for the values nobody labelled.

On labelled rows the label decides: a teacher on the wrong side of it is ignored there. On mixed values only the teacher speaks.
A student tested on a group of sources learns from teachers that never saw that group, and reads no value made from it.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
import numpy as np
import torch
from torch.nn import functional as F

from paths import OUT as SHARED
from paths import WORK
from student_model import DEVICE, Data, Recipe

OUT = WORK / "distill"
RULE = -7.6, 5.9  # where the teacher puts its usual benign value and attack


@dataclass(frozen=True)
class DistillRecipe(Recipe):
    """Without a teacher this is the Student's own recipe."""

    teacher: str = ""  # file in `scores/`; rule: no teacher, a mixed value with any piece of an attack is called an attack
    soft: float = 0.0  # weight of the teacher on labelled rows; the labels weigh 1
    free: int = 0  # mixed values per epoch, next to the labelled rows
    heat: float = 2.0  # divides both scores before they are compared, so that the order among clear cases counts too

    def data(self):
        return Taught(self) if self.teacher else Data(self)


class Taught(Data):
    def __init__(self, r):
        super().__init__(r)
        with np.load(SHARED / (r.copies + ".npz")) as f:  # `build_unlabeled_mixtures.py` writes the copies and the mixed values to one file
            self.free_fold, kind, size = f["free_fold"], f["free_kind"], len(f["lengths"])
        n = len(self.t["views"])
        self.first_free = n + size - len(self.free_fold)
        if r.teacher == "rule":
            assert not r.soft
            scores = np.zeros((4, n + size), np.float32)
            scores[:, self.first_free :] = np.where(kind == "benign", *RULE)
        else:
            scores = np.load(OUT / "scores" / (r.teacher + ".npy"))
        assert scores.shape == (4, n + size), "scores of another file"
        self.taught = torch.as_tensor(scores, device=DEVICE)

    def epoch(self, rng, rows, hard, copies=True):
        ids, value = super().epoch(rng, rows, hard, copies)
        if not self.r.free:
            return ids, value
        usable = np.flatnonzero(self.free_fold != self.fold) + self.first_free
        ids = np.concatenate([ids, np.full(self.r.free, -1)])
        value = np.concatenate([value, rng.choice(usable, self.r.free, replace=False)])
        order = rng.permutation(len(ids))
        return ids[order], value[order]

    def loss(self, z, rows, values):
        known = rows >= 0
        score = self.taught[0 if self.fold is None else self.fold + 1, torch.as_tensor(values, device=DEVICE)]
        agrees = (score > 0) == (self.y[rows] > 0.5)
        weight = torch.where(known, self.r.soft * agrees, 1.0)
        heat = self.r.heat
        soft = F.binary_cross_entropy_with_logits(z[:, 0] / heat, torch.sigmoid(score / heat), reduction="none") * heat**2
        # Both parts are averages over the whole batch, so mixed values do not make a labelled row count more.
        return super().loss(z[known], rows[known], values) * known.float().mean() + (soft * weight).mean()
