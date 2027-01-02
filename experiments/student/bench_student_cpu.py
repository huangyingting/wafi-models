"""Single-thread CPU time of one parsed request, relative to the starting recipe on the same requests.

    CUDA_VISIBLE_DEVICES= cpu.py RUN[:request-stage] ...

Covers n-gram hashing, the forward pass and the request maximum. Parsing and decoding happen before this and are the same for
every recipe. Each request runs in every recipe in turn, so machine load affects all of them alike.
"""
import json
import re
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import OUT
from student_model import DEVICE, Recipe, Student
from train_student import RUNS

BEGIN = 2166136261, 84696351
WORD = re.compile(rb"[a-z0-9]*[0-9][a-z0-9]*")
ZERO = bytes(48 if 48 <= c <= 57 else c for c in range(256))
MASK = bytes(48 if 48 <= c <= 57 else 120 for c in range(256))


def fold(m):
    """`fold_shapes` for one token that has a digit."""
    t = m[0]
    if len(t) >= 12 and not t.isdigit() and len(re.findall(rb"[0-9]", t)) >= 2:
        return t.translate(MASK)
    return t.translate(ZERO)


def grams(windows, r, shaped):
    data = np.concatenate(windows)
    sizes = np.array([len(w) for w in windows])
    left = np.repeat(sizes.cumsum(), sizes) - np.arange(len(data))
    lower = np.where((data >= 65) & (data <= 90), data + 32, data).astype(np.uint8) if r.lowercase else data
    out = []
    for seed, table in zip(BEGIN, (lower, shaped)):
        if table is None:
            continue
        table = np.append(table, np.zeros(r.max_n, np.uint8)).astype(np.uint32)
        h = np.full(len(data), seed, np.uint32)
        if shaped is not None and seed == BEGIN[1] and r.shape_diff:
            change = np.append(shaped != lower, np.zeros(r.max_n, bool))
            new = change[: len(data)].copy()
        else:
            change, new = None, np.ones(len(data), bool)
        for n in range(1, r.max_n + 1):
            h = (h ^ table[n - 1 : n - 1 + len(data)]) * np.uint32(16777619)
            if change is not None:
                new |= change[n - 1 : n - 1 + len(data)]
            if n >= r.min_n:
                out.append(np.where(new & (left >= n), (h ^ h >> 16 if r.buckets > 65536 else h) & (r.buckets - 1), r.buckets))
    x = np.stack(out, 1).ravel()
    keep = x < r.buckets
    bag = np.repeat(np.arange(len(sizes)), sizes * len(out))
    return torch.from_numpy(x[keep].astype(np.int64)), torch.from_numpy(np.bincount(bag[keep], minlength=len(sizes)))


def score(model, r, fields, views):
    values = fields + [v for v in views if len(v) <= r.view_limit or not r.view_limit] if r.views else fields
    windows, shaped = [], []
    for v in values:
        starts = [*range(0, max(len(v) - r.window, 0), r.window - r.overlap), max(len(v) - r.window, 0)]
        windows += [v[s : s + r.window] for s in starts]
        if r.shape:
            folded = np.frombuffer(WORD.sub(fold, v.tobytes().lower()), np.uint8)
            shaped += [folded[s : s + r.window] for s in starts]
    return model(*grams(windows, r, np.concatenate(shaped) if shaped else None))[:, 0].max().item()


@torch.inference_mode()
def main():
    assert DEVICE == "cpu", "set CUDA_VISIBLE_DEVICES= "
    torch.set_num_threads(1)
    with np.load(OUT / "exam.npz") as f:
        e = {k: f[k] for k in ("data", "lengths", "views", "fields", "counts", "ok", "label", "confirm")}
    n = len(e["views"])
    start = e["lengths"].cumsum() - e["lengths"]
    first, first_view = e["counts"].cumsum() - e["counts"], e["views"].cumsum() - e["views"]
    get = lambda i: e["data"][start[i] : start[i] + e["lengths"][i]]
    pool = np.flatnonzero(e["ok"] & (e["counts"] > 0) & (e["label"] == 0) & (e["confirm"] == 0))
    runs = {}
    for name in ["s0_start", *sys.argv[1:]]:
        with np.load(RUNS / name / "seed1.npz") as f:
            r, want = Recipe(**json.loads(str(f["recipe"]))), f["val"]
        model = Student(r).eval()
        model.load_state_dict(load_file(RUNS / name / "seed1.safetensors"))
        runs[name] = r, model, want, []
    worst = 0
    for i in np.random.default_rng(3).choice(pool, 2000, replace=False):
        ids = e["fields"][first[i] : first[i] + e["counts"][i]]
        fields = [get(j) for j in ids]
        views = [get(n + k) for j in ids for k in range(first_view[j], first_view[j] + e["views"][j])]
        for r, model, want, times in runs.values():
            took = []
            for _ in range(3):
                t = perf_counter_ns()
                value = score(model, r, fields, views)
                took.append(perf_counter_ns() - t)
            times.append(min(took) / 1e6)
            worst = max(worst, abs(value - want[i]))
    assert worst < 0.01, worst
    base = np.percentile(runs["s0_start"][3], [50, 95])
    for name, (*_, times) in runs.items():
        p = np.percentile(times, [50, 95])
        print(f"{name:22s} P50 {p[0]:.2f} ms  P95 {p[1]:.2f} ms  | against the start {p[0] / base[0]:.2f}x {p[1] / base[1]:.2f}x")


if __name__ == "__main__":
    main()
