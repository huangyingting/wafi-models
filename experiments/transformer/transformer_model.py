"""Transformer recipe: the CNN path's inputs and decisions with attention in place of convolutions.

Linear layers run on all positions of a batch in one row, as in the CNN. Only attention needs a rectangle, so windows of similar
length share one and short fields never pay for long ones.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
import torch
from torch import nn
from torch.nn import functional as F

from cnn_model import Block, Cnn, CnnRecipe
from paths import WORK

OUT = WORK / "transformer"
CHAMPION = Path(__file__).with_name("champion.json")
FAR = 32  # relative distances from here on share one learned bias
torch.backends.cuda.enable_cudnn_sdp(False)  # it compiles a kernel for every new shape, and every batch has new shapes


@dataclass(frozen=True)
class TransformerRecipe(CnnRecipe):
    """Defaults reproduce the earlier Transformer on all classes (`input512/net.py`).

    `front = "byte"` with `patch = 1` gives one position per byte, with a larger `patch` one position per that many bytes.
    """

    layers: int = 2
    heads: int = 4
    near: str = ""  # how attention knows distances: "" only through `place`, rope: rotated queries and keys, bias: learned per head
    lag: int = 0  # with one position per byte: how many bytes before it a position sees directly
    plan: str = ""  # kind of each layer, a: attention, c: convolution; "" is attention everywhere

    home = OUT

    @property
    def pack(self):
        return 1 << 20 if self.patch == 1 else 1 << 22

    def model(self):
        return Former(self)


class Attention(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.heads, self.near = r.heads, r.near
        self.qkv = nn.Linear(r.width, 3 * r.width)
        self.out = nn.Linear(r.width, r.width)
        if r.near == "bias":
            self.bias = nn.Parameter(torch.zeros(r.heads, 2 * FAR + 1))

    def forward(self, x, layout):
        q, k, v = self.qkv(x).view(len(x), 3, self.heads, -1).unbind(1)
        if self.near == "rope":
            q, k = turn(q, *layout.angle), turn(k, *layout.angle)
        # One row with room for the padding of every rectangle. Each position is copied once: indexing padding with a shared
        # position would make its gradient wait for all of them.
        line = v.new_zeros(layout.room, 3, *v.shape[1:]).index_copy(0, layout.slot, torch.stack([q, k, v], 1))
        out, start = [], 0
        for valid in layout.groups:
            mask = valid[:, None, None, :]
            if self.near == "bias":
                i = torch.arange(valid.shape[1], device=x.device)
                near = self.bias[:, (i[:, None] - i).clamp(-FAR, FAR) + FAR].to(v.dtype)
                mask = near[None].masked_fill(~mask, -torch.inf)
            part = line[start : start + valid.numel()].view(*valid.shape, 3, *v.shape[1:]).permute(2, 0, 3, 1, 4)
            out.append(F.scaled_dot_product_attention(*part, attn_mask=mask).transpose(1, 2).flatten(0, 1).flatten(1))
            start += valid.numel()
        return self.out(torch.cat(out).index_select(0, layout.slot))


def turn(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(x.dtype)


class AttentionBlock(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.norm = nn.LayerNorm(r.width)
        self.mix = Attention(r)
        self.ff = nn.Sequential(nn.LayerNorm(r.width), nn.Linear(r.width, 2 * r.width), nn.GELU(), nn.Linear(2 * r.width, r.width))
        self.drop = nn.Dropout(r.dropout)

    def forward(self, x, layout):
        x = x + self.drop(self.mix(self.norm(x), layout))
        return x + self.drop(self.ff(x))


class Layout:
    """Where the positions of each window are in the row, as rectangles of windows of similar length."""

    def __init__(self, owner, sizes, turn_dim):
        first = sizes.cumsum(0) - sizes
        level = torch.ceil(torch.log2(sizes.clamp_min(4).float())).long()
        place = torch.arange(len(owner), device=owner.device) - first[owner]
        begin = torch.zeros_like(sizes)  # of each window in the row with room for padding
        self.groups, self.room = [], 0
        for n in level.unique().tolist():
            rows = (level == n).nonzero()[:, 0]
            longest = int(sizes[rows].max())
            self.groups.append(torch.arange(longest, device=sizes.device) < sizes[rows][:, None])
            begin[rows] = self.room + torch.arange(len(rows), device=sizes.device) * longest
            self.room += len(rows) * longest
        self.slot = begin[owner] + place
        if turn_dim:
            angle = place[:, None, None] * 1000.0 ** -(torch.arange(turn_dim, device=owner.device) / turn_dim)
            self.angle = angle.cos(), angle.sin()


class Former(Cnn):
    @staticmethod
    def block(r, i):
        return Block(r, i) if r.plan[i : i + 1] == "c" else AttentionBlock(r)

    def byte_layers(self, r):
        return (r.patch if r.patch > 1 else 1 + r.lag) * r.byte_dim

    def read(self, x, owner, lens, slot):
        r = self.r
        if r.patch > 1:
            return [x.new_zeros(len(owner) * r.patch, x.shape[1]).index_copy_(0, slot, x).view(len(owner), -1)]
        # `owner` has one entry per byte here. Bytes before the start of a window are zero.
        return [x] + [F.pad(x, (0, 0, i, 0))[: len(x)] * (owner == F.pad(owner, (i, 0), value=-1)[: len(x)])[:, None] for i in range(1, r.lag + 1)]

    def mix(self, x, owner, patches):
        r = self.r
        layout = Layout(owner, patches, r.width // r.heads // 2 if r.near == "rope" else 0)
        for block in self.blocks:
            x = block(x, layout if isinstance(block, AttentionBlock) else owner)
        return x
