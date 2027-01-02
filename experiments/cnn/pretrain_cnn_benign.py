"""Teach a CNN what normal content looks like before it sees a label.

    pretrain_cnn_benign.py NAME key=value ... [--steps N]

Hides runs of bytes and predicts them from both sides. Only benign training values are used, so the model never sees an attack
of a source that a fold model must not know, and one file serves all four models of a seed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import CHAMPION, DECIDE, CnnRecipe
from paths import OUT as SHARED
from student_model import DEVICE, spread
from cnn_raw_bytes_model import FINE, MASK

HIDE = 0.2  # share of bytes
SPAN = 2, 12  # bytes
DROP = 0.1  # share of visible n-grams


def main(kind=CnnRecipe, champion=CHAMPION):
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("changes", nargs="*")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--memory", type=float, default=0.15)
    a = p.parse_intermixed_args()
    torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.set_num_threads(2)
    r = kind.load(champion, **dict(c.split("=", 1) for c in a.changes))
    with np.load(SHARED / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "value", "label", "freq")}
    rows = np.flatnonzero(t["label"] == 0)
    edges = (t["freq"][rows].clip(1) ** 0.5).cumsum()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    table = r.table(t["data"], t["lengths"], np.zeros(len(t["lengths"]), np.int64))
    encoder = (r.model().encoder if r.net == "byte" else r.model()).to(DEVICE).train()
    cells = FINE if r.net == "byte" else r.patch
    guess = nn.Sequential(nn.LayerNorm(r.width), nn.Linear(r.width, cells * 256)).to(DEVICE)
    lower = table.tables[0][1]
    params = [*encoder.parameters(), *guess.parameters()]
    opt = torch.optim.AdamW(params, lr=r.lr, weight_decay=r.decay, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=r.lr, total_steps=a.steps + 2, pct_start=0.05)
    total = hit = torch.zeros((), device=DEVICE)
    for step in range(1, a.steps + 1):
        ids = rows[np.searchsorted(edges, rng.random(a.rows) * edges[-1], "right").clip(max=len(rows) - 1)]
        windows = torch.as_tensor(table.first[t["value"][ids]], device=DEVICE)
        lens = table.size[windows]
        size = int(lens.sum())
        begin = torch.rand(size, device=DEVICE) < HIDE / (sum(SPAN) / 2)
        at = begin.nonzero()[:, 0]
        n = torch.randint(SPAN[0], SPAN[1] + 1, (len(at),), device=DEVICE)
        hidden = torch.zeros(size, dtype=torch.bool, device=DEVICE)
        hidden[spread(at, n).clamp(max=size - 1)] = True
        with torch.autocast("cuda", torch.bfloat16):
            if r.net == "byte":
                x, _ = table.grams(windows)
                y, _ = encoder(x.masked_fill(hidden[:, None], MASK), lens)
                cell, slot = (v[hidden] for v in encoder.cell)
            else:
                inputs = table.grams(windows, DROP, hidden)
                y, _, _ = encoder.encode(*inputs)
                cell, slot = inputs[-1][hidden] // cells, inputs[-1][hidden] % cells
            z = guess(y[cell]).view(-1, cells, 256)[torch.arange(len(cell), device=DEVICE), slot].float()
        want = (table.raw if r.net == "byte" else lower)[spread(table.start[windows], lens)[hidden]].long()
        loss = F.cross_entropy(z, want)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        total, hit = total + loss.detach(), hit + (z.argmax(1) == want).float().mean()
        if step % 1000 == 0:
            print(f"{a.name} step {step} loss {total.item() / 1000:.4f} hidden bytes right {hit.item() / 10:.1f}%", flush=True)
            total = hit = torch.zeros((), device=DEVICE)
    out = r.home / "pretrained"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in encoder.state_dict().items() if not k.startswith(DECIDE)}, out / f"{a.name}.pt")
    (out / f"{a.name}.json").write_text(json.dumps(dict(recipe=r.dump(), steps=a.steps, rows=a.rows), indent=1))


if __name__ == "__main__":
    main()
