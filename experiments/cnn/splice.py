"""Write training values placed inside long benign text, for `Recipe.copies = "hosted"` with `even_copies`.

Only 388 attack values are longer than 512 bytes, so a model hardly ever sees an attack surrounded by other content. Every
attack gets copies inside a part of a long benign value. Benign values get the same treatment, so the seam is no sign of an
attack. `even_copies` must be on: fewer benign values than attacks have copies, and a model that saw attacks spliced more often
learned that long content is an attack. The payload itself is never rewritten.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "student"))
from common import OUT

COPIES = 4  # per attack
BENIGN = 0.3  # share of benign values that get one copy
LONGEST = 2000  # longer values are not spliced
HOST = 200, 3000  # bytes around the value, drawn evenly on a log scale


def main():
    with np.load(OUT / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "value", "label")}
    start = t["lengths"].cumsum() - t["lengths"]
    size = t["lengths"][t["value"]]
    rng = np.random.default_rng(13)
    word = np.isin(np.arange(256), np.frombuffer(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-%", np.uint8)) | (np.arange(256) > 127)
    hosts = t["value"][(t["label"] == 0) & (size >= HOST[0])]
    count = np.where(t["label"] == 1, COPIES, rng.random(len(size)) < BENIGN) * (size <= LONGEST)
    rows = np.repeat(np.arange(len(size)), count)
    out, lengths, before = [], np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
    for k, i in enumerate(rows):
        host = rng.choice(hosts)
        n = min(int(np.exp(rng.uniform(*np.log(HOST)))), t["lengths"][host])
        a = start[host] + rng.integers(t["lengths"][host] - n + 1)
        around = t["data"][a : a + n]
        # Between two characters of which at least one is no letter or digit, so no word is cut in half.
        edge = np.flatnonzero(~(word[around[:-1]] & word[around[1:]])) + 1
        cut = int(rng.choice(edge)) if len(edge) else int(rng.choice([0, n]))
        v = t["value"][i]
        out += [around[:cut], t["data"][start[v] : start[v] + size[i]], around[cut:]]
        lengths[k], before[k] = n + size[i], cut
    np.savez(OUT / "hosted.npz", data=np.concatenate(out), lengths=lengths, first=count.cumsum() - count, count=count,
             before=before, payload=size[rows])
    print("copies", len(rows), "of attacks", int(count[t["label"] == 1].sum()), "bytes", lengths.sum(), "median", np.median(lengths))


if __name__ == "__main__":
    main()
