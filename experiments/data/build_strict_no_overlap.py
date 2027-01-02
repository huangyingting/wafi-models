"""The same training data without any benign value that validation also has, however common it is.

    build_strict_no_overlap.py                                              write the data to WORK/strict
    WAFI_WORK=/data/wafi-work/strict experiments/cnn/train_cnn.py try NAME ...   train on it, here or in the Student path's folder

A recipe that only learned common words loses its lead under this rule. Values keep their ids, so other files that go by value id still fit.
"""
import sys
from pathlib import Path
import json
import os

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT, WORK, sha
from build_train_eval_sets import key


def main():
    out = WORK / "strict" / "student"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / "exam.npz") as f:
        data, ends = f["data"].tobytes(), f["lengths"].cumsum()
        held = {key(data[a:b]) for a, b in zip(ends - f["lengths"], ends)}
    with np.load(OUT / "train.npz") as f:
        t = dict(f)
    data, ends = t["data"].tobytes(), t["lengths"].cumsum()
    seen = np.array([key(data[ends[v] - t["lengths"][v] : ends[v]]) in held for v in t["value"]])
    assert not seen[t["label"] == 1].any(), "an attack value of validation trains"
    for name in ("value", "label", "mask", "source", "base", "freq", "fold"):
        t[name] = t[name][~seen]
    print("benign values dropped", int(seen.sum()), "left", int((t["label"] == 0).sum()))
    np.savez(out / "train.npz", **t)
    for name in ("exam.npz", "syntax.npy"):
        if not (out / name).exists():
            os.symlink(OUT / name, out / name)
    doc = json.loads((OUT / "data.json").read_text())
    doc["sha256"]["train.npz"] = sha(out / "train.npz")
    (out / "data.json").write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
