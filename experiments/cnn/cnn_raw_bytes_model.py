"""A CNN built for what a CNN is good at, instead of one that reads the Student's hashed n-grams.

- It reads bytes. An n-gram that training never saw still resembles others; in a hash table it means nothing.
- Every position decides for itself and the highest decision wins, so long content cannot dilute an attack. Nothing sees where in
  the value it is.
- One pass covers the whole value. Windows only cut values that are longer than `window`.
- Three resolutions: bytes for spelling, 4 bytes for tokens, 16 bytes for the surroundings. Together they see about 150 bytes
  to each side.
- Training starts values at a random place of the 16-byte grid, so a decision does not depend on how a payload lines up with it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cnn_model import OUT, Block, Line, Packed, segments
from student_model import CLASSES, DEVICE, fold_shapes, spread

FINE, COARSE = 4, 16
MASK = 256


class Bytes(Packed):
    """Gives the bytes of windows in order."""

    def __init__(self, data, lengths, r, views=None):
        super().__init__(np.zeros(0, np.uint8), lengths, r, views)
        put = lambda a: torch.as_tensor(a, device=DEVICE)
        self.raw = put(data)
        self.folded = fold_shapes(self.raw, put(lengths.cumsum() - lengths), put(lengths)) if r.byte_fold else None

    def grams(self, windows, drop=0.0):
        lens = self.size[windows]
        at = spread(self.start[windows], lens)
        x = self.raw[at].int()[:, None]
        if self.folded is not None:
            x = torch.cat([x, self.folded[at].int()[:, None] + 257], 1)
        if drop:
            x = x.masked_fill((torch.rand(len(x), device=DEVICE) < drop)[:, None], MASK)
        return x, lens

    def forward(self, model, ids, drop=0.0):
        model.value_of = torch.repeat_interleave(torch.arange(len(ids), device=DEVICE), torch.as_tensor(self.counts[ids], device=DEVICE))
        return super().forward(model, ids, drop)


def pool(x, cell, n, size):
    total, peak = segments(x, cell, n)
    return torch.cat([total / size**0.5, peak], 1)


class Encoder(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.r = r
        self.byte = nn.Embedding(514 if r.byte_fold else 257, r.byte_dim)
        self.near = nn.ModuleList([Line(r.byte_dim, r.stem, 5), Line(r.stem, r.stem, 5)])
        self.to_fine = nn.Linear(2 * r.stem, r.width)
        self.fine = nn.ModuleList(Block(r, i) for i in range(r.fine))
        self.to_coarse = nn.Linear(2 * r.width, r.width)
        self.coarse = nn.ModuleList(Block(r, i) for i in range(r.coarse))
        self.back = nn.Linear(r.width, r.width)

    def forward(self, x, lens):
        """Features of every 4-byte cell, and the window each cell belongs to."""
        n = len(lens)
        owner = torch.repeat_interleave(torch.arange(n, device=lens.device), lens)
        phase = torch.randint(0, COARSE, (n,), device=lens.device) if self.training and self.r.shift else torch.zeros_like(lens)
        place = torch.arange(len(owner), device=lens.device) - (lens.cumsum(0) - lens)[owner] + phase[owner]
        # Cells before the first byte stay empty, so they are not created.
        skip = phase // FINE
        cells = (phase + lens + FINE - 1) // FINE - skip
        cell = (cells.cumsum(0) - cells - skip)[owner] + place // FINE
        x = F.gelu(self.near[0](self.byte(x).sum(1), owner))
        x = x + F.gelu(self.near[1](x, owner))
        home = torch.repeat_interleave(torch.arange(n, device=lens.device), cells)
        x = self.to_fine(pool(x, cell, len(home), FINE))
        for block in self.fine:
            x = block(x, home)
        if len(self.coarse):
            up = (phase + lens + COARSE - 1) // COARSE
            ratio = COARSE // FINE
            nth = torch.arange(len(home), device=lens.device) - (cells.cumsum(0) - cells - skip)[home]
            big = (up.cumsum(0) - up)[home] + nth // ratio
            y = self.to_coarse(pool(x, big, int(up.sum()), ratio))
            far = torch.repeat_interleave(torch.arange(n, device=lens.device), up)
            for block in self.coarse:
                y = block(y, far)
            x = x + self.back(y)[big]
        self.cell = cell, place % FINE
        return x, home


class ByteCnn(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.r = r
        self.encoder = Encoder(r)
        if r.init:
            self.encoder.load_state_dict(torch.load(OUT / "pretrained" / f"{r.init}.pt", weights_only=True))
        self.local = nn.Sequential(nn.LayerNorm(r.width), nn.Linear(r.width, r.hidden), nn.GELU(), nn.Dropout(r.dropout), nn.Linear(r.hidden, 1 + CLASSES))

    def forward(self, x, lens):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.training and lens.is_cuda):
            x, home = self.encoder(x, lens)
            x = self.local(x).float()
        self.parts = (x[:, 0], home) if self.training else None
        return segments(x, home, len(lens))[1]

    def extra_loss(self, y):
        """Each position of an attack should say attack: it sees most of the payload, and the maximum alone teaches one position."""
        if not self.r.dense:
            return 0
        z, home = self.parts
        value = self.value_of[home]
        each = F.softplus(-z) * y[value]
        size = torch.bincount(value, minlength=len(y)).clamp_min(1)
        return self.r.dense * (each / size[value]).sum() / len(y)
