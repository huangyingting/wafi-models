"""Write values that nobody labelled, for a teacher to judge: pieces and mixtures of training values.

Every field of a benign training request is already a benign example, so hardly any natural value is left without a label.
What a label cannot say is how much of an attack may be missing before it stops being one. These values ask exactly that:

    cut     part of an attack
    cross   the start of one attack and the end of another
    graft   part of an attack inside a short benign value
    benign  the start of one benign value and the end of another

Values seen in validation or in the source holdout are left out. `free_fold` is the group of sources the attack came from, so that
a student tested on that group never reads them. The file continues `padded.npz`, whose copies `Recipe.augment` uses.

`mix.py padded` writes `mixed_padded.npz`: the same values, a share of them inside harmless content like the labelled copies.
"""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "cnn"))
import numpy as np

from splice import HOST, MADE_UP, common_words, surround  # first: it puts the Student path's folder on the path

from common import OUT as SHARED
from common import WORK
from prepare import key

OUT = WORK / "distill"
KINDS = {"cut": 0.35, "cross": 0.15, "graft": 0.25, "benign": 0.25}
COUNT = 1_200_000
BATCH = 3000
LONGEST = 1000
PADDED = 0.3


def piece(v, rng, low, high):
    n = max(3, int(len(v) * rng.uniform(low, high)))
    a = rng.integers(0, max(len(v) - n, 0) + 1)
    return v[a : a + n]


def read(i):
    return T["data"][T["start"][i] : T["start"][i] + T["size"][i]].tobytes()


def make(job):
    seed, kind = job
    rng = np.random.default_rng([17, seed])
    out = []
    while len(out) < BATCH:
        if kind == "benign":
            a, b = (read(i) for i in rng.choice(BENIGN, 2))
            fold = -1
        else:
            i = rng.choice(ATTACK)
            a, fold = read(i), int(T["fold"][i])
        if kind == "cut":
            v = piece(a, rng, 0.2, 0.9)
        elif kind == "graft":
            host = read(rng.choice(BENIGN))
            at = rng.integers(0, len(host) + 1)
            v = host[:at] + piece(a, rng, 0.1, 0.8) + host[at:]
        else:
            if kind == "cross":
                b = read(rng.choice(GROUP[fold]))
            v = a[: int(len(a) * rng.uniform(0.2, 0.8))] + b[int(len(b) * rng.uniform(0.2, 0.8)) :]
        if len(v) >= 3 and key(v) not in SEEN:
            out.append((v, fold))
    return kind, out


def every(table, ids):
    start = table["lengths"].cumsum() - table["lengths"]
    return [table["data"][a : a + n].tobytes() for a, n in zip(start[ids], table["lengths"][ids])]


def pad(values, t, start):
    rng = np.random.default_rng(19)
    size = t["lengths"][t["value"]]
    hosts = t["value"][(t["label"] == 0) & (size >= HOST[0])]
    words = common_words(t, start, hosts, rng)
    for i in np.flatnonzero(rng.random(len(values)) < PADDED):
        around, cut = surround(t, start, hosts, rng.choice(list(MADE_UP), p=list(MADE_UP.values())), words, rng)
        values[i] = around[:cut].tobytes() + values[i] + around[cut:].tobytes()


def main(padded=False):
    global T, ATTACK, BENIGN, GROUP, SEEN
    with np.load(SHARED / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "value", "label", "fold", "hold_fields")}
    with np.load(SHARED / "exam.npz") as f:
        e = {k: f[k] for k in ("data", "lengths", "views")}
    SEEN = {key(v) for v in every(e, np.arange(len(e["views"]))) + every(t, np.unique(t["hold_fields"]))}
    SEEN -= {key(v) for v in every(t, t["value"][t["label"] == 0])}  # common benign values are in validation too and may train
    start = t["lengths"].cumsum() - t["lengths"]
    T = dict(data=t["data"], start=start[t["value"]], size=t["lengths"][t["value"]], fold=t["fold"])
    short = (T["size"] >= 4) & (T["size"] <= LONGEST)
    ATTACK, BENIGN = np.flatnonzero((t["label"] == 1) & short), np.flatnonzero((t["label"] == 0) & short)
    GROUP = {k: ATTACK[T["fold"][ATTACK] == k] for k in range(-1, 3)}
    jobs = list(enumerate(kind for kind, share in KINDS.items() for _ in range(int(COUNT * share / BATCH))))
    with mp.get_context("fork").Pool(24) as pool:
        made = [(kind, *row) for kind, rows in pool.imap(make, jobs) for row in rows]
    unique = {}
    for kind, v, fold in made:
        unique.setdefault(v, (kind, fold))
    values = list(unique)
    kinds, fold = np.array([unique[v][0] for v in values]), np.array([unique[v][1] for v in values])
    if padded:
        pad(values, t, start)
    with np.load(SHARED / "padded.npz") as f:
        p = {k: f[k] for k in ("data", "lengths", "first", "count")}
    np.savez(OUT / ("mixed_padded.npz" if padded else "mixed.npz"), data=np.concatenate([p["data"], np.frombuffer(b"".join(values), np.uint8)]),
             lengths=np.concatenate([p["lengths"], [len(v) for v in values]]), first=p["first"], count=p["count"],
             free_kind=kinds, free_fold=fold)
    print("values", len(values), {k: int((kinds == k).sum()) for k in KINDS})
    print("by source group", {k: int((fold == k).sum()) for k in range(-1, 3)})
    rng = np.random.default_rng(0)
    for k in KINDS:
        for i in rng.choice(np.flatnonzero(kinds == k), 3, replace=False):
            print(k, values[i][:100])


if __name__ == "__main__":
    main("padded" in sys.argv[1:])
