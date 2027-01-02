"""Byte-sequence trial. Compare the original stem to a shared ordered n-gram stem."""
import os
from pathlib import Path
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F

DIR = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v8local/arch2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from byte_sequence_models import ByteModel, Block
from build_context_width_splits import local
from wafi_models.waf_attack.features import FeatureSpec, split_windows

MODELS=("gram_cnn","gram_transformer","byte_cnn","byte_transformer")
WIDTHS=(512,1024,128)
PATCH=8
HIDDEN=96


def windows_for(row,spec):
    for view in row["views"]:
        for part in split_windows(view.encode(),spec):
            hint=local(row,part.decode("utf8","replace")).encode()
            yield (b"\x01"+hint+b"\x02"+part).lower()


def spec_for(width):
    assert width in WIDTHS
    return FeatureSpec(single_pass_bytes=width,window_bytes=width,window_overlap=width//2)


def ordered_grams(ids):
    # FNV low 16 bits are independent of the high bits. Index zero is reserved for padding.
    raw=F.pad(ids.to(torch.int32),(0,4))
    n=ids.shape[1]
    h=((raw[:,:n]-1)^(2166136261 & 65535))*403 & 65535
    terms=[]
    for offset in (1,2,3,4):
        nxt=raw[:,offset:offset+n]
        h=((h^(nxt-1))*403)&65535
        terms.append(torch.where(nxt!=0,h+1,0))
    return torch.stack(terms,-1)


class GramModel(nn.Module):
    """Preserve overlapping grams at stride one, then mix groups of eight adjacent starts."""
    def __init__(self,kind):
        super().__init__()
        self.emb=nn.Embedding(65537,32,padding_idx=0)
        nn.init.normal_(self.emb.weight,std=.01)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.proj=nn.Linear(64,HIDDEN)
        self.blocks=nn.ModuleList(Block(kind,i) for i in range(3 if kind=="cnn" else 2))
        self.skip=nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,14))
        self.head=nn.Sequential(nn.LayerNorm(2*HIDDEN),nn.Linear(2*HIDDEN,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,14))
        freq=torch.exp(-math.log(10000.)*torch.arange(0,HIDDEN,2)/HIDDEN)
        a=torch.arange(256)[:,None]*freq
        self.register_buffer("pos",torch.cat((a.sin(),a.cos()),1),persistent=False)

    def forward(self,ids,lengths):
        grams=ordered_grams(ids)
        if self.training:
            grams=grams.masked_fill(torch.rand_like(grams,dtype=torch.float32)<.25,0)
        grams=F.pad(grams,(0,0,0,(-grams.shape[1])%PATCH)).reshape(len(ids),-1,4*PATCH)
        valid=torch.arange(grams.shape[1],device=ids.device)[None,:]*PATCH<(lengths[:,None]-1)
        groups=grams.reshape(-1,4*PATCH)
        count=(grams!=0).sum(2,keepdim=True).float()
        sums=F.embedding_bag(groups,self.emb.weight,mode="sum",padding_idx=0).reshape(len(ids),-1,32)
        peaks=F.embedding_bag(groups,self.emb.weight,mode="max",padding_idx=0).reshape_as(sums)
        skip=torch.cat([sums.sum(1)/count.sum(1).clamp_min(1).sqrt(),
                        peaks.masked_fill(~valid[...,None],-torch.inf).amax(1)],-1)
        x=self.proj(torch.cat((sums/count.clamp_min(1).sqrt(),peaks),-1))
        x=x+.025*self.pos[:x.shape[1]].to(x.dtype)
        for layer in self.blocks:
            x=layer(x,valid)
        mean=(x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        maximum=x.masked_fill(~valid[...,None],-torch.inf).amax(1)
        return self.skip(skip)+self.head(torch.cat((mean,maximum),-1))


def model_for(arch):
    assert arch in MODELS
    stem,kind=arch.split("_")
    return GramModel(kind) if stem=="gram" else ByteModel(kind)
