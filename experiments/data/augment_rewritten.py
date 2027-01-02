"""Write rewritten copies of training values for `Recipe.augment`.

Attacks and benign values go through the same rewrites, so a rewrite is never a sign of an attack by itself. Case and
blank rewrites only apply to attack classes where the payload still works afterwards; `cAt /ETC/passwd` is no attack.
Noise comes from benign training values. The rewrites and words that `mutate.py` keeps for evaluation are not used.
"""
import sys
from pathlib import Path
import multiprocessing as mp
import random

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT
from wafi_models.waf_attack.mutate import NoiseSource, embed_in_noise, random_case, spaces_to_blanks

COPIES = 6  # per attack
BENIGN = 0.5  # share of benign values that get one copy
LONGEST = 2000  # longer values are not rewritten
LONG_NOISE = 0.25
CASE = 1 << 0 | 1 << 1 | 1 << 3  # sql, lookup, xss
BLANKS = 1 << 0  # sql


def rewrite(text, mask, label, rng):
    case, blanks = (True, True) if not label else (mask & ~CASE == 0, mask & ~BLANKS == 0)
    if case and rng.random() < 0.3:
        text = random_case(text, rng)
    if blanks and rng.random() < 0.3:
        text = spaces_to_blanks(text, rng)
    kind = rng.random()
    if kind < LONG_NOISE:
        around = rng.choice(LONG)
        cut = rng.choice([0, len(around), rng.randint(0, len(around))])
        return f"{around[:cut]} {text} {around[cut:]}"
    if kind < 0.8:
        return embed_in_noise(text, NOISE, rng, len(text) + 400)
    return text


def work(job):
    seed, rows = job
    rng = random.Random(seed)
    return [[rewrite(v.decode("utf8", "surrogateescape"), m, y, rng).encode("utf8", "surrogateescape") for _ in range(n)] for v, m, y, n in rows]


def main():
    global NOISE, LONG
    with np.load(OUT / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "value", "label", "mask")}
    ends = t["lengths"].cumsum()
    buf = t["data"].tobytes()
    value = lambda i: buf[ends[i] - t["lengths"][i] : ends[i]]
    size = t["lengths"][t["value"]]
    rng = np.random.default_rng(11)
    benign = np.flatnonzero(t["label"] == 0)
    text = lambda rows: [value(t["value"][i]).decode("utf8", "replace") for i in rows]
    NOISE = NoiseSource(text(rng.choice(benign[size[benign] <= 400], 200_000, replace=False)))
    long = benign[(size[benign] > 500) & (size[benign] <= 6000)]
    LONG = text(rng.choice(long, min(20_000, len(long)), replace=False))
    print("long benign values", len(long))
    count = np.where(t["label"] == 1, COPIES, rng.random(len(size)) < BENIGN) * (size <= LONGEST)
    todo = np.flatnonzero(count)
    jobs = ((k, [(value(t["value"][i]), int(t["mask"][i]), int(t["label"][i]), int(count[i])) for i in part])
            for k, part in enumerate(np.array_split(todo, 400)))
    with mp.Pool(16) as pool:
        copies = [c for block in pool.imap(work, jobs) for row in block for c in row]
    lengths = np.array([len(c) for c in copies])
    np.savez(OUT / "augmented.npz", data=np.frombuffer(b"".join(copies), np.uint8), lengths=lengths, first=count.cumsum() - count, count=count)
    print("copies", len(copies), "bytes", lengths.sum(), "attack rows with copies", int((count[t["label"] == 1] > 0).sum()))
    for i in rng.choice(np.flatnonzero((t["label"] == 1) & (count > 0)), 6, replace=False):
        j = (count.cumsum() - count)[i]
        print(value(t["value"][i])[:70], "->", copies[j][:110])


if __name__ == "__main__":
    main()
