"""Shared 512-byte+structure inputs and readout; only the sequence mixer changes."""
import os
from pathlib import Path
import sys
import math

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v8local/arch"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_context_width_splits import local
from wafi_models.waf_attack.features import split_windows, FeatureSpec

SPEC = FeatureSpec(single_pass_bytes=512, window_bytes=512, window_overlap=256)
D = 96


def windows(row):
    for v in row["views"]:
        for part in split_windows(v.encode(), SPEC):
            prefix = local(row, part.decode("utf8", "replace"))
            yield (b"\x01" + prefix.encode() + b"\x02" + part).lower()


class Block(nn.Module):
    def __init__(self, arch, level):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.drop = nn.Dropout(.1)
        self.cnn = arch == "cnn"
        if self.cnn:
            dilation = 2**level
            self.c1 = nn.Conv1d(D, D, 3, padding=dilation, dilation=dilation)
            self.c2 = nn.Conv1d(D, D, 3, padding=dilation, dilation=dilation)
        else:
            self.qkv = nn.Linear(D, 3*D)
            self.proj = nn.Linear(D, D)
            self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2*D), nn.GELU(), nn.Linear(2*D, D))

    def forward(self, x, valid):
        z = self.norm(x)
        if self.cnn:
            z = self.c1((z*valid[...,None]).transpose(1,2))
            z = self.c2(F.gelu(z)*valid[:,None,:]).transpose(1,2)
            return x + self.drop(z)
        b,n,_ = z.shape
        q,k,v = self.qkv(z).reshape(b,n,3,4,D//4).permute(2,0,3,1,4).unbind(0)
        z = F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        x = x + self.drop(self.proj(z.transpose(1,2).reshape(b,n,D)))
        return x + self.drop(self.ff(x))


class ByteModel(nn.Module):
    def __init__(self, arch):
        super().__init__()
        assert arch in ("cnn","transformer")
        self.emb = nn.Embedding(257, 32, padding_idx=0)
        self.stem = nn.ModuleList([nn.Conv1d(32,64,5,2,2),nn.Conv1d(64,D,5,2,2)])
        self.blocks = nn.ModuleList(Block(arch,i) for i in range(3 if arch=="cnn" else 2))
        self.head = nn.Sequential(nn.LayerNorm(2*D),nn.Linear(2*D,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,14))
        freqs = torch.exp(-math.log(10000.)*torch.arange(0,D,2)/D)
        angles = torch.arange(512)[:,None]*freqs
        self.register_buffer("pos",torch.cat([angles.sin(),angles.cos()],1),persistent=False)

    def forward(self, ids, lengths):
        x = self.emb(ids).transpose(1,2)
        for conv in self.stem:
            lengths = (lengths+1)//2
            x = F.gelu(conv(x))
            valid = torch.arange(x.shape[2],device=x.device)[None,:]<lengths[:,None]
            x = x*valid[:,None,:]
        x = x.transpose(1,2)
        x = x + .1*self.pos[:x.shape[1]].to(x.dtype)
        for block in self.blocks:
            x = block(x,valid)
        avg = (x*valid[...,None]).sum(1)/lengths[:,None].to(x.dtype)
        peak = x.masked_fill(~valid[...,None],-torch.inf).amax(1)
        return self.head(torch.cat((avg,peak),1))
