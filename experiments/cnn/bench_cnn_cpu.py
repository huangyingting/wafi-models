"""Single-thread CPU time of one parsed request, relative to the first recipe of its path. The Student champion runs along for reference.

    CUDA_VISIBLE_DEVICES= cpu.py RUN ... [--requests N]

All fields of a request go through one forward pass. Covers cutting, hashing, folding and the model. Parsing and decoding happen
before this and are the same for every recipe. Each request runs in every recipe in turn, so machine load affects all alike.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import OUT, CnnRecipe
from paths import OUT as SHARED
from student_model import DEVICE, Recipe


@torch.inference_mode()
def main(kind=CnnRecipe, folder=OUT, start="n0_start", others=()):
    """`others`: name, recipe type and folder of more runs to time next to this path's."""
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--requests", type=int, default=1000)
    a = p.parse_args()
    assert DEVICE == "cpu", "set CUDA_VISIBLE_DEVICES= "
    torch.set_num_threads(1)
    with np.load(SHARED / "exam.npz") as f:
        e = {k: f[k] for k in ("data", "lengths", "views", "fields", "counts", "ok", "label", "confirm")}
    n = len(e["views"])
    at = e["lengths"].cumsum() - e["lengths"]
    first, first_view = e["counts"].cumsum() - e["counts"], e["views"].cumsum() - e["views"]
    get = lambda i: e["data"][at[i] : at[i] + e["lengths"][i]]
    pool = np.flatnonzero(e["ok"] & (e["counts"] > 0) & (e["label"] == 0) & (e["confirm"] == 0))
    runs = {}
    for name, kind, folder in [(start, kind, folder), ("a3_freq", Recipe, SHARED), *others, *((x, kind, folder) for x in a.names)]:
        with np.load(folder / "runs" / name / "seed1.npz") as f:
            r, want = kind(**json.loads(str(f["recipe"]))), f["val"]
        model = r.model().eval()
        model.load_state_dict(load_file(folder / "runs" / name / "seed1.safetensors"))
        runs[name] = r, model, want, [], []
    for i in np.random.default_rng(3).choice(pool, a.requests, replace=False):
        ids = e["fields"][first[i] : first[i] + e["counts"][i]]
        fields = [get(j) for j in ids]
        views = [get(n + k) for j in ids for k in range(first_view[j], first_view[j] + e["views"][j])]
        for r, model, want, times, gaps in runs.values():
            values = fields + views if r.views else fields
            took = []
            for _ in range(3):
                t = perf_counter_ns()
                data, lengths = np.concatenate(values), np.array([len(v) for v in values])
                table = r.table(data, lengths, e["views"][ids] if r.views else None)
                score = table.forward(model, np.arange(len(ids)))[:, 0].max().item()
                took.append(perf_counter_ns() - t)
            times.append(min(took) / 1e6)
            gaps.append(abs(score - want[i]))
    base = np.percentile(runs[start][3], [50, 95, 99])
    for name, (*_, times, gaps) in runs.items():
        p = np.percentile(times, [50, 95, 99])
        print(f"{name:22s} P50 {p[0]:6.2f} ms  P95 {p[1]:6.2f} ms  P99 {p[2]:6.2f} ms  mean {np.mean(times):6.2f} | against the start {p[0] / base[0]:.2f}x {p[1] / base[1]:.2f}x"
              f" | largest score difference from the GPU {max(gaps):.4f}", flush=True)


if __name__ == "__main__":
    main()
