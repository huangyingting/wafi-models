"""Write training values placed inside long benign text, for `Recipe.copies = "hosted"` with `even_copies`.

Only 388 attack values are longer than 512 bytes, so a model hardly ever sees an attack surrounded by other content. Every
attack gets copies inside a part of a long benign value. Benign values get the same treatment, so the seam is no sign of an
attack. `even_copies` must be on: fewer benign values than attacks have copies, and a model that saw attacks spliced more often
learned that long content is an attack. The payload itself is never rewritten.

`build_padded_spliced.py padded` writes `Recipe.copies = "padded"`: part of the surroundings is made up (words, form fields, one repeated byte),
as an attacker would pad a request, and some benign copies are padding only. Random letters and random JSON are left out on
purpose: `transformer/hide.py` tests with them.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT

COPIES = 4  # per attack
BENIGN = 0.3  # share of benign values that get one copy
LONGEST = 2000  # longer values are not spliced
HOST = 200, 3000  # bytes around the value, drawn evenly on a log scale
MADE_UP = {"real": 0.55, "words": 0.2, "form": 0.15, "run": 0.1}  # surroundings of padded copies
EMPTY = 0.25  # share of benign padded copies without the value
LETTERS = np.frombuffer(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", np.uint8)
WORD = np.isin(np.arange(256), np.concatenate([LETTERS, np.frombuffer(b"_-%", np.uint8)])) | (np.arange(256) > 127)


def made_up(kind, n, words, rng):
    """`n` bytes of invented harmless content."""
    if kind == "run":
        byte = rng.integers(33, 127) if rng.random() < 0.5 else rng.choice(LETTERS)
        return np.full(n, byte, np.uint8)
    picks = [words[i] for i in rng.integers(0, len(words), n // 3 + 2)]
    if kind == "words":
        text = b" ".join(picks)
    else:
        numbers = rng.integers(0, 10**6, len(picks))
        text = b"&".join(w + b"=" + (b"%d" % v if v % 2 else picks[v % len(picks)]) for w, v in zip(picks, numbers))
    return np.frombuffer(text[:n], np.uint8)


def common_words(t, start, hosts, rng):
    """Words of benign traffic."""
    found = []
    for h in rng.choice(hosts, 20000):
        found += re.findall(rb"(?<![\w+/])[A-Za-z]{2,12}(?![\w+/=])", t["data"][start[h] : start[h] + 2000].tobytes())
    times = Counter(found)
    return [w for w in found if times[w] >= 20]  # no scraps of encoded data


def surround(t, start, hosts, kind, words, rng):
    """Harmless content, and where to put a value into it."""
    host = rng.choice(hosts)
    n = min(int(np.exp(rng.uniform(*np.log(HOST)))), t["lengths"][host])
    a = start[host] + rng.integers(t["lengths"][host] - n + 1)
    around = t["data"][a : a + n]
    if kind != "real":
        around = made_up(kind, int(np.exp(rng.uniform(*np.log(HOST)))), words, rng)
    # Between two characters of which at least one is no letter or digit, so no word is cut in half.
    edge = np.flatnonzero(~(WORD[around[:-1]] & WORD[around[1:]])) + 1
    return around, int(rng.choice(edge)) if len(edge) else int(rng.choice([0, len(around)]))


def main(padded=False):
    with np.load(OUT / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "value", "label")}
    start = t["lengths"].cumsum() - t["lengths"]
    size = t["lengths"][t["value"]]
    rng = np.random.default_rng(13)
    hosts = t["value"][(t["label"] == 0) & (size >= HOST[0])]
    count = np.where(t["label"] == 1, COPIES, rng.random(len(size)) < BENIGN) * (size <= LONGEST)
    rows = np.repeat(np.arange(len(size)), count)
    words, kinds = None, np.full(len(rows), "real")
    if padded:
        words = common_words(t, start, hosts, rng)
        kinds = rng.choice(list(MADE_UP), len(rows), p=list(MADE_UP.values()))
        empty = (t["label"][rows] == 0) & (rng.random(len(rows)) < EMPTY)
    payload = size[rows].copy()
    out, lengths, before = [], np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
    for k, i in enumerate(rows):
        around, cut = surround(t, start, hosts, kinds[k], words, rng)
        v = t["value"][i]
        if padded and empty[k]:
            payload[k] = 0
        out += [around[:cut], t["data"][start[v] : start[v] + payload[k]], around[cut:]]
        lengths[k], before[k] = len(around) + payload[k], cut
    np.savez(OUT / ("padded.npz" if padded else "hosted.npz"), data=np.concatenate(out), lengths=lengths, first=count.cumsum() - count, count=count,
             before=before, payload=payload)
    print("copies", len(rows), "of attacks", int(count[t["label"] == 1].sum()), "bytes", lengths.sum(), "median", np.median(lengths))


if __name__ == "__main__":
    main("padded" in sys.argv[1:])
