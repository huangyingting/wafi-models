"""CNN recipe: the Student path's data, training loop and referee with a model that keeps byte order.

Every window of a batch lies on one long line, with a gap between two windows that is wider than any kernel reaches. A short
field then costs what its own length costs, and no window sees another.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paths import OUT as SHARED
from paths import WORK
from student_model import CLASSES, DEVICE, Recipe, Values, fold_shapes, spread

OUT = WORK / "cnn"
HOLE = 3  # patches
SYNTAX = 2 * CLASSES  # per language: a fragment parses, a dangerous construct is complete
DECIDE = "skip.", "head.", "local.", "syntax."  # layers that only labels can train
CHAMPION = Path(__file__).with_name("champion.json")


@dataclass(frozen=True)
class CnnRecipe(Recipe):
    """Defaults reproduce the earlier CNN on all classes (`input512/net.py`), fed like the Student's start."""

    lr: float = 0.0015
    decay: float = 0.01
    drop: float = 0.25
    dim: int = 32
    front: str = "gram"  # gram: hashed n-grams of each patch; byte: convolution over raw bytes; both
    patch: int = 8  # bytes per position
    width: int = 96
    layers: int = 3
    kernel: int = 3
    grow: int = 2  # dilation of layer i is grow ** i
    byte_dim: int = 32
    cell: int = 0  # bytes: cut them in cells of this many bytes and convolve over cells; 0: convolve over every byte
    slide: bool = False  # training starts each window at a random place of its first patch
    holes: float = 0.0  # share of training patches hidden in runs of HOLE, in windows long enough to keep other evidence
    place: bool = True  # add the position in the window
    spot: float = 0.0  # weight of the loss that asks every position that sees no attack to say benign
    syntax: float = 0.0  # weight of the labels of `experiments/data/syntax_labels/`: which languages parse in the value, only asked in training
    byte_fold: bool = False  # also show each byte with digits and random tokens folded
    head: str = "pool"  # pool: one decision from the average and maximum; local: a decision per patch, keep the highest; both
    bag: bool = True  # add a decision from all n-grams of the window, without order
    dropout: float = 0.1
    net: str = "patch"  # patch: the earlier CNN; byte: `cnn_raw_bytes_model.py`, which uses the fields below
    stem: int = 64
    fine: int = 2  # blocks at 4 bytes per position
    coarse: int = 3  # blocks at 16 bytes per position
    shift: bool = True  # training starts each window at a random place of the 16-byte grid
    dense: float = 0.0  # weight of the loss that asks every position of an attack, not just the best one
    init: str = ""  # pretrained encoder

    home = OUT  # folder of the path
    pack = 1 << 20  # bytes per scoring batch

    def model(self):
        if self.net == "byte":
            from cnn_raw_bytes_model import ByteCnn
            return ByteCnn(self)
        return Cnn(self)

    def table(self, data, lengths, views):
        if self.net == "byte":
            from cnn_raw_bytes_model import Bytes
            return Bytes(data, lengths, self, views)
        return Ordered(data, lengths, self, views)


class Packed(Values):
    """Scores batches of equal bytes. Batches of equal window counts need too much memory once bytes go through convolutions."""

    def __init__(self, data, lengths, r, views=None):
        super().__init__(data, lengths, r, views)
        self.bytes = np.bincount(np.repeat(np.arange(len(self.counts)), self.counts), self.size.cpu().numpy())

    @torch.inference_mode()
    def score(self, model, ids, pack=None):
        pack = pack or self.r.pack
        model.eval()
        out = torch.empty(len(ids), device=DEVICE)
        order = np.argsort(self.bytes[ids], kind="stable")
        total = self.bytes[ids][order].cumsum()
        for part in np.split(order, np.flatnonzero(np.diff(total // pack)) + 1):
            out[torch.as_tensor(part, device=DEVICE)] = self.forward(model, ids[part])[:, 0]
        return out.cpu().numpy()


class Ordered(Packed):
    """Gives n-grams grouped by patch and the raw bytes, both in order."""

    def __init__(self, data, lengths, r, views=None):
        super().__init__(data, lengths, r, views)
        self.raw = self.folded = None
        if r.front != "gram":
            self.raw = torch.as_tensor(data, device=DEVICE)
            if r.byte_fold:
                put = lambda a: torch.as_tensor(a, device=DEVICE)
                self.folded = fold_shapes(self.raw, put(lengths.cumsum() - lengths), put(lengths))

    def label(self, t, lengths, views, copies):
        """Labels for training beyond attack and class."""
        n = len(views) - (0 if copies is None else len(copies["lengths"]))
        if self.r.syntax:
            bits = np.load(SHARED / "syntax.npy")[:, 0]
            assert len(bits) == n
            if copies is not None:
                bits = np.concatenate([bits, np.repeat(bits[t["value"]], copies["count"])])
            self.parsed = torch.as_tensor(bits.astype(np.int64), device=DEVICE)
        if self.r.spot:
            self.mark_quiet(t, lengths, views, copies, n)

    def mark_quiet(self, t, lengths, views, copies, n):
        """Mark the bytes from which no position sees an attack: benign values, and the text around a spliced attack."""
        attack = np.zeros(len(views), bool)
        attack[t["value"]] = t["label"] == 1
        if copies is not None:
            attack[n:] = np.repeat(t["label"] == 1, copies["count"])
        every = np.concatenate([attack, np.repeat(attack, views)])
        quiet = np.repeat(~every, lengths)
        if copies is not None:
            reach = self.r.patch * (1 + self.r.kernel // 2 * sum(self.r.grow**i for i in range(self.r.layers)))
            start = (lengths.cumsum() - lengths)[n : len(views)]
            for a, size, b, c in zip(start[attack[n:]], copies["lengths"][attack[n:]], copies["before"][attack[n:]], copies["payload"][attack[n:]]):
                quiet[a : a + max(b - reach, 0)] = quiet[a + min(b + c + reach, size) : a + size] = True
        self.quiet = torch.as_tensor(quiet, device=DEVICE)

    def forward(self, model, ids, drop=0.0):
        z = super().forward(model, ids, drop)
        model.extra = 0
        if self.r.spot and model.training:
            each = F.softplus(model.each) * self.still
            model.extra = self.r.spot * each.sum() / self.still.sum().clamp_min(1)
        if self.r.syntax and model.training:
            ids = torch.as_tensor(ids, device=DEVICE)
            owner = torch.repeat_interleave(torch.arange(len(ids), device=DEVICE), torch.as_tensor(self.counts, device=DEVICE)[ids])
            parsed = segments(model.parsed, owner, len(ids))[1]
            want = (self.parsed[ids][:, None] >> torch.arange(SYNTAX, device=DEVICE) & 1).float()
            model.extra = model.extra + self.r.syntax * F.binary_cross_entropy_with_logits(parsed, want)
        return z

    def grams(self, windows, drop=0.0, hide=None):
        """`hide` marks bytes of these windows that no input may reveal. `pretrain_cnn_benign.py` asks for them."""
        r = self.r
        lens = self.size[windows]
        at = spread(self.start[windows], lens)
        bag = torch.repeat_interleave(torch.arange(len(lens), device=DEVICE), lens)
        place = at - self.start[windows][bag]
        phase = torch.randint(0, r.patch, (len(lens),), device=DEVICE) if drop and r.slide else torch.zeros_like(lens)
        patches = (phase + lens + r.patch - 1) // r.patch
        slot = ((patches.cumsum(0) - patches) * r.patch + phase)[bag] + place
        patch = slot // r.patch
        if drop and r.spot:
            self.still = torch.ones(int(patches.sum()), device=DEVICE).scatter_reduce_(0, patch, self.quiet[at].float(), "amin")
        hidden = None
        if drop and r.holes:
            hidden = torch.rand(int(patches.sum()), device=DEVICE) < r.holes / HOLE
            hidden = sum(hidden.roll(i) for i in range(HOLE)).bool() & torch.repeat_interleave(patches >= 4 * HOLE, patches)
            hidden = hidden[patch]
        grams = sizes = raw = None
        if r.front != "byte":
            out = []
            for seed, table in self.tables:
                h = torch.full((len(at),), seed, dtype=torch.int64, device=DEVICE)
                plain = self.tables[0][1]
                new = None if table is plain or not r.shape_diff else torch.zeros(len(at), dtype=torch.bool, device=DEVICE)
                for n in range(1, r.max_n + 1):
                    h = ((h ^ table[at + n - 1]) * 16777619) & 0xFFFFFFFF
                    if new is not None:
                        new = new | (table[at + n - 1] != plain[at + n - 1])
                    if n >= r.min_n:
                        fits = lens[bag] - place >= n
                        out.append(torch.where(fits if new is None else fits & new, (h ^ h >> 16 if r.buckets > 65536 else h) & (r.buckets - 1), -1))
            x = torch.stack(out, 1)
            keep = x >= 0
            if drop:
                keep &= torch.rand(x.shape, device=DEVICE) >= drop
            if hidden is not None:
                keep &= ~hidden[:, None]
            if hide is not None:
                before = F.pad(hide.long().cumsum(0), (1, r.max_n), value=0)
                before[len(hide) + 1 :] = before[len(hide)]
                i = torch.arange(len(hide), device=DEVICE)
                keep &= torch.stack([before[i + n] == before[i] for n in range(r.min_n, r.max_n + 1)] * len(self.tables), 1)
            grams, sizes = x[keep], torch.bincount(patch, weights=keep.sum(1).float(), minlength=int(patches.sum())).long()
        if r.front != "gram":
            raw = self.raw[at].int()[:, None]
            if r.byte_fold:
                raw = torch.cat([raw, self.folded[at].int()[:, None] + 257], 1)
            if drop:
                raw = raw.masked_fill((torch.rand(len(raw), device=DEVICE) < drop / 2)[:, None], 256)
            for hole in (hidden, hide):
                if hole is not None:
                    raw = raw.masked_fill(hole[:, None], 256)
        return grams, sizes, patches, raw, lens, slot


def segments(x, owner, n):
    """Sum and maximum of the rows of each owner."""
    total = x.new_zeros(n, x.shape[1]).index_add_(0, owner, x)
    peak = x.new_full((n, x.shape[1]), -torch.inf).scatter_reduce(0, owner[:, None].expand_as(x), x, "amax", include_self=False)
    return total, peak


class Line(nn.Module):
    """A convolution over windows laid out on one line."""

    def __init__(self, width, out, kernel, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(width, out, kernel, padding=dilation * (kernel // 2), dilation=dilation)
        self.reach = dilation * (kernel // 2)

    def forward(self, x, owner):
        at = torch.arange(len(x), device=x.device) + owner * self.reach
        line = x.new_zeros(len(x) + int(owner[-1]) * self.reach, x.shape[1])
        line[at] = x
        if x.is_cuda:
            return self.conv(line.T[None])[0].T[at]
        # The same sums as one matrix product. PyTorch has no fast dilated convolution for the CPU.
        kernel, step = self.conv.kernel_size[0], self.conv.dilation[0]
        line = F.pad(line, (0, 0, self.reach, self.reach))
        x = torch.cat([line[at + i * step] for i in range(kernel)], 1)
        return F.linear(x, self.conv.weight.permute(0, 2, 1).flatten(1), self.conv.bias)


class Block(nn.Module):
    def __init__(self, r, i):
        super().__init__()
        self.norm = nn.LayerNorm(r.width)
        self.mix = Line(r.width, r.width, r.kernel, r.grow**i)
        self.ff = nn.Sequential(nn.LayerNorm(r.width), nn.Linear(r.width, 2 * r.width), nn.GELU(), nn.Linear(2 * r.width, r.width))
        self.drop = nn.Dropout(r.dropout)

    def forward(self, x, owner):
        x = x + self.drop(self.mix(self.norm(x), owner))
        return x + self.drop(self.ff(x))


class Cnn(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.r = r
        size = 0
        if r.front != "byte":
            self.emb = nn.Embedding(r.buckets, r.dim)
            nn.init.normal_(self.emb.weight, std=0.01)
            if r.bag:
                self.skip = nn.Sequential(nn.Linear(2 * r.dim, r.hidden), nn.SiLU(), nn.Linear(r.hidden, 1 + CLASSES))
            size += 2 * r.dim
        if r.front != "gram":
            self.byte = nn.Embedding(513 if r.byte_fold else 257, r.byte_dim)
            size += self.byte_layers(r)
        self.proj = nn.Linear(size, r.width)
        self.blocks = nn.ModuleList(self.block(r, i) for i in range(r.layers))
        decide = lambda size: nn.Sequential(nn.LayerNorm(size), nn.Linear(size, r.hidden), nn.GELU(), nn.Dropout(r.dropout), nn.Linear(r.hidden, 1 + CLASSES))
        if r.head != "local":
            self.head = decide(2 * r.width)
        if r.head != "pool":
            self.local = decide(r.width)
        if r.syntax:
            self.syntax = nn.Linear(r.width, SYNTAX)
        a = torch.arange(r.window // r.patch + 2)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, r.width, 2) / r.width)
        self.register_buffer("pos", 0.025 * torch.cat((a.sin(), a.cos()), 1), persistent=False)
        if r.net == "patch" and r.init:
            left = self.load_state_dict(torch.load(r.home / "pretrained" / f"{r.init}.pt", weights_only=True), strict=False)
            assert not left.unexpected_keys and all(k.startswith(DECIDE) for k in left.missing_keys), left

    block = Block

    def byte_layers(self, r):
        """Makes the layers between the byte embedding and the patches. Returns how many features they give a patch."""
        if r.cell:
            self.near = nn.ModuleList([nn.Linear(r.cell * r.byte_dim, 2 * r.byte_dim), Line(2 * r.byte_dim, 2 * r.byte_dim, 3)])
        else:
            self.near = nn.ModuleList([Line(r.byte_dim, 2 * r.byte_dim, 5), Line(2 * r.byte_dim, 2 * r.byte_dim, 5)])
        return 4 * r.byte_dim

    def forward(self, grams, sizes, patches, raw, lens, slot):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.training and patches.is_cuda):
            return self.body(grams, sizes, patches, raw, lens, slot).float()

    def body(self, *inputs):
        x, owner, skip = self.encode(*inputs)
        patches, n = inputs[2], len(inputs[2])
        if self.r.syntax and self.training:
            self.parsed = segments(self.syntax(x), owner, n)[1].float()
        if self.r.head != "local":
            total, peak = segments(x, owner, n)
            skip = skip + self.head(torch.cat([total / patches[:, None], peak], 1))
        if self.r.head != "pool":
            x = self.local(x)
            self.each = x[:, 0].float() if self.training else None
            skip = skip + segments(x, owner, n)[1]
        return skip

    def extra_loss(self, y):
        return self.extra

    def encode(self, grams, sizes, patches, raw, lens, slot):
        """Features of every patch, the window each belongs to, and the decision from the bag of n-grams."""
        n = len(patches)
        owner = torch.repeat_interleave(torch.arange(n, device=patches.device), patches)
        parts, skip = [], 0
        if grams is not None:
            pos = sizes.cumsum(0) - sizes
            total = F.embedding_bag(grams, self.emb.weight, pos, mode="sum")
            peak = F.embedding_bag(grams, self.emb.weight, pos, mode="max")
            parts += [total / sizes.clamp_min(1).sqrt()[:, None], peak]
            if self.r.bag:
                count = torch.zeros(n, device=total.device).index_add_(0, owner, sizes.float())
                skip = self.skip(torch.cat([segments(total, owner, n)[0] / count.clamp_min(1).sqrt()[:, None], segments(peak, owner, n)[1]], 1))
        if raw is not None:
            parts += self.read(self.byte(raw).sum(1), owner, lens, slot)
        x = self.proj(torch.cat(parts, 1))
        if self.r.place:
            x = x + self.pos[torch.arange(len(owner), device=owner.device) - (patches.cumsum(0) - patches)[owner]]
        return self.mix(x, owner, patches), owner, skip

    def read(self, x, owner, lens, slot):
        """Features of every patch from its embedded bytes."""
        if self.r.cell:
            cells = self.r.patch // self.r.cell
            x = x.new_zeros(len(owner) * self.r.patch, x.shape[1]).index_copy_(0, slot, x).view(len(owner) * cells, -1)
            x = F.gelu(self.near[0](x))
            x = x + F.gelu(self.near[1](x, owner.repeat_interleave(cells)))
            x = x.view(len(owner), cells, -1)
            return [x.mean(1), x.amax(1)]
        window = torch.repeat_interleave(torch.arange(len(lens), device=lens.device), lens)
        x = F.gelu(self.near[0](x, window))
        x = x + F.gelu(self.near[1](x, window))
        total, peak = segments(x, slot // self.r.patch, len(owner))
        return [total / math.sqrt(self.r.patch), peak]

    def mix(self, x, owner, patches):
        for block in self.blocks:
            x = block(x, owner)
        return x
