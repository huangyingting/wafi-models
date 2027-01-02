"""How many attacks are still found once they are hidden in harmless content. All paths, same attacks and same padding.

    hide.py student:a3_freq cnn:j2_shape_slide transformer:g1_mix ...

The long attacks of validation do not show this: most of those that are missed are one project's sandbox escapes, missed for what
they are and not for where they are. Here every attack is short, was never trained on and appears alone and inside each padding.
Two kinds of padding, `letters` and `json`, are never used by `experiments/data/build_padded_spliced.py`, so a model cannot have learned them. Harmless values
go through the same padding, which shows what the padding itself costs in false alarms.

Models get raw bytes only. Recipes with decoded input would also see decoded copies, so this is their lower bound.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from transformer_model import OUT, TransformerRecipe
from cnn_model import OUT as CNN
from cnn_model import CnnRecipe
from paths import OUT as SHARED
from paths import WORK
from student_model import DEVICE, Recipe, Referee

from student_distill_model import OUT as DISTILL
from student_distill_model import DistillRecipe

PATHS = {"student": (Recipe, SHARED), "cnn": (CnnRecipe, CNN), "transformer": (TransformerRecipe, OUT), "distill": (DistillRecipe, DISTILL)}
TRAINED, NEW = ("real", "words", "form", "run"), ("letters", "json")
SIZES = 1024, 8192
COUNT = 2000
LETTERS = np.frombuffer(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", np.uint8)
WORDS = (b"the of and to in is you that it he was for on are as with his they at be this have from or one had by word but not what all "
         b"were we when your can said there use an each which she do how their if will up other about out many then them these so some "
         b"her would make like him into time has look two more write go see number no way could people my than first water been call "
         b"who oil its now find long down day did get come made may part").split()


def padding(kind, size, rng):
    if kind == "run":
        return bytes([rng.choice(LETTERS)]) * size
    if kind == "letters":
        return rng.choice(LETTERS, size).tobytes()
    if kind == "words":
        return b" ".join(WORDS[i] for i in rng.integers(0, len(WORDS), size // 3))[:size]
    word = lambda n: rng.choice(LETTERS, n).tobytes()
    if kind == "form":
        return b"&".join(WORDS[rng.integers(len(WORDS))] + b"=" + word(8) for _ in range(size // 11 + 1))[:size]
    return (b"{" + b",".join(b'"' + word(8) + b'":"' + word(12) + b'"' for _ in range(size // 26 + 1)))[:size]


def build():
    """Texts to score, and for each block what it is. Same for every model."""
    with np.load(SHARED / "exam.npz") as f:
        e = {k: f[k] for k in ("data", "lengths", "fields", "counts", "target", "group", "longest")}
    judge, rng = Referee(), np.random.default_rng(7)
    start, first = e["lengths"].cumsum() - e["lengths"], e["counts"].cumsum() - e["counts"]
    get = lambda v: e["data"][start[v] : start[v] + e["lengths"][v]].tobytes()
    of = lambda i: e["fields"][first[i] : first[i] + e["counts"][i]]
    attacks, groups = [], set()
    for i in rng.permutation(judge.attack):
        if e["target"][i] <= 512 and e["group"][i] not in groups and len(attacks) < COUNT:
            groups.add(e["group"][i])
            attacks.append(get(next(v for v in of(i) if e["lengths"][v] == e["target"][i])))
    benign = rng.permutation(judge.benign)
    short = [v for i in benign[: 3 * COUNT] for v in of(i) if 20 <= e["lengths"][v] <= 512]
    harmless = [get(v) for v in rng.choice(np.unique(short), COUNT, replace=False)]
    hosts = {}
    for i in benign[e["longest"][benign] >= min(SIZES)]:
        for v in of(i):
            if e["lengths"][v] >= min(SIZES):
                hosts.setdefault(e["data"][start[v] : start[v] + 12].tobytes(), get(v))
    hosts = list(hosts.values())
    blocks = {("attack", "alone", 0): attacks, ("benign", "alone", 0): harmless}
    for size in SIZES:
        for kind in TRAINED + NEW:
            if kind == "real" and size > min(SIZES):
                continue  # too few different long values
            pads = [hosts[rng.integers(len(hosts))][:size] if kind == "real" else padding(kind, size, rng) for _ in range(COUNT)]
            at = rng.integers(0, size + 1, COUNT)
            blocks["padding", kind, size] = pads
            for what, values in (("attack", attacks), ("benign", harmless)):
                blocks[what, kind, size] = [p[:a] + v + p[a:] for p, a, v in zip(pads, at, values)]
    blocks["padding", "every byte", 0] = [bytes([b]) * n for b in range(33, 127) for n in (20, 100, 1000)]
    print("attacks", len(attacks), "harmless", len(harmless), "hosts", len(hosts), flush=True)
    return judge, blocks


def main(names):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.12)
    judge, blocks = build()
    texts = [t for b in blocks.values() for t in b]
    lengths = np.array([len(t) for t in texts])
    data = np.frombuffer(b"".join(texts), np.uint8).copy()
    ends = np.cumsum([len(b) for b in blocks.values()])
    (WORK / "hide").mkdir(exist_ok=True)
    for name in names:
        path, recipe = name.split(":")
        kind, folder = PATHS[path]
        rows = []
        for file in sorted((folder / "runs" / recipe).glob("seed?.npz")):
            with np.load(file) as f:
                r, val = kind(**json.loads(str(f["recipe"]))), f["val"][judge.benign]
            model = r.model().to(DEVICE)
            model.load_state_dict(load_file(file.with_suffix(".safetensors")))
            table = r.table(data, lengths, np.zeros(len(texts), np.int64))
            parts = np.split(table.score(model, np.arange(len(texts))), ends[:-1])
            del table
            rows.append({str(b): {"/".join(map(str, k)): 100 * float((s > judge.cutoff(val, b, None)).mean()) for k, s in zip(blocks, parts)}
                         for b in (0.001, 0.005)})
        if not rows:
            print(name, "has no runs")
            continue
        doc = {b: {k: float(np.mean([x[b][k] for x in rows])) for k in rows[0][b]} for b in rows[0]}
        for b, d in doc.items():
            pick = lambda what, kinds: [v for k, v in d.items() if k.split("/")[0] == what and k.split("/")[1] in kinds]
            d.update(trained=np.mean(pick("attack", TRAINED)), new=np.mean(pick("attack", NEW)), worst=min(pick("attack", TRAINED + NEW)),
                     benign=np.mean(pick("benign", TRAINED + NEW)))
        (WORK / "hide" / f"{path}.{recipe}.json").write_text(json.dumps(dict(mean=doc, seeds=rows), indent=1))
        for b, d in doc.items():
            print(f"{recipe:16s} n{len(rows)} {100 * float(b):.1f}% alone {d['attack/alone/0']:5.1f} | padded with "
                  + " ".join(f"{k} {d[f'attack/{k}/1024']:.1f}" for k in TRAINED + NEW)
                  + f" | trained kinds {d['trained']:.1f} new kinds {d['new']:.1f} worst {d['worst']:.1f} | benign alone {d['benign/alone/0']:.2f}"
                  f" padded {d['benign']:.2f} one byte repeated {d['padding/every byte/0']:.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
