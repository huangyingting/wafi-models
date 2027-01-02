"""All encoders consume identical byte windows; metadata only scales payload features."""
import os
import math
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from wafi_models.waf_attack.features import FeatureSpec, hash_ngrams
from wafi_models.waf_attack.student_ngram_mlp import WafiAttackStudent

BASE = "microsoft/deberta-v3-xsmall"
SPEC = FeatureSpec(single_pass_bytes=512, window_bytes=512, window_overlap=256, decode=False, fold_space=False)


@lru_cache(maxsize=1)
def vocabulary():
    return json.loads((Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "input512/vocab.json").read_text())


@lru_cache(maxsize=4096)
def metadata(s):
    if not s:
        return [0]*6
    fields = s.split()
    return [vocabulary().get(v,0) for v in fields] + [0]*(6-len(fields))


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Embedding(len(vocabulary())+1, dim, padding_idx=0)
        nn.init.zeros_(self.scale.weight)

    def forward(self, x, meta):
        m = self.scale(meta).sum(1)
        if self.training:
            m = m * (torch.rand(len(x), 1, device=x.device) >= .35)
        return x * (1 + .25 * (m*8).tanh()).to(x.dtype)


class Student(WafiAttackStudent):
    def __init__(self):
        super().__init__()
        self.gate = Gate(128)

    def forward(self, data, pos, context):
        lens = torch.diff(pos)
        if self.training:
            keep = torch.rand(len(data), device=data.device) >= .4
            ix = F.pad(keep.to(torch.int32).cumsum(0), (1,0))
            pos = ix[pos]
            data = data[keep]
            lens = torch.diff(pos)
        total = F.embedding_bag(data, self.emb.weight, pos[:-1], mode="sum") / lens.clamp_min(1).sqrt()[:, None]
        peak = F.embedding_bag(data, self.emb.weight, pos[:-1], mode="max")
        x = self.gate(torch.cat([total, peak], 1), context)
        return self.fc2(F.silu(self.fc1(x))) + self.skip(x)


class Block(nn.Module):
    def __init__(self, cnn, i):
        super().__init__()
        self.cnn = cnn
        self.norm = nn.LayerNorm(96)
        self.drop = nn.Dropout(.1)
        if cnn:
            self.mix = nn.Conv1d(96, 96, 3, padding=2**i, dilation=2**i)
        else:
            self.qkv = nn.Linear(96, 288)
            self.out = nn.Linear(96, 96)
        self.ff = nn.Sequential(nn.LayerNorm(96), nn.Linear(96,192), nn.GELU(), nn.Linear(192,96))

    def forward(self, x, valid):
        z = self.norm(x)
        if self.cnn:
            z = self.mix((z*valid[..., None]).transpose(1,2)).transpose(1,2)
        else:
            q,k,v = self.qkv(z).view(*z.shape[:2],3,4,24).permute(2,0,3,1,4).unbind(0)
            attended = F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
            z = self.out(attended.transpose(1,2).reshape_as(z))
        x = x + self.drop(z)
        return x + self.drop(self.ff(x))


class Sequence(nn.Module):
    """Shared ordered byte n-grams, eight starts per patch; only the mixer differs."""
    def __init__(self, cnn):
        super().__init__()
        self.emb = nn.Embedding(65537,32,padding_idx=0)
        nn.init.normal_(self.emb.weight,std=.01)
        nn.init.zeros_(self.emb.weight[0])
        self.proj = nn.Linear(64,96)
        self.blocks = nn.ModuleList(Block(cnn,i) for i in range(3 if cnn else 2))
        self.gate = Gate(256)
        self.head = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,14))
        self.skip = nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,14))
        a = torch.arange(64)[:,None] * torch.exp(-math.log(10000.)*torch.arange(0,96,2)/96)
        self.register_buffer("pos",torch.cat((a.sin(),a.cos()),1),persistent=False)

    def forward(self, data, lengths, context):
        b, n = data.shape
        ids = F.pad(data, (0,(-n)%32)).reshape(b,-1,32)
        if self.training:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device)<.25, 0)
        valid = torch.arange(ids.shape[1],device=data.device)[None,:]*32 < lengths[:,None]
        count = ids.ne(0).sum(2,keepdim=True).float()
        groups = ids.flatten(0,1)
        sums = F.embedding_bag(groups,self.emb.weight,mode="sum",padding_idx=0).reshape(b,-1,32)
        peaks = F.embedding_bag(groups,self.emb.weight,mode="max",padding_idx=0).reshape_as(sums)
        def maximum(x):
            return x.masked_fill(~valid[...,None],-torch.inf).amax(1)
        global_sum = sums.sum(1)/count.sum(1).clamp_min(1).sqrt()
        x = self.proj(torch.cat([sums/count.clamp_min(1).sqrt(),peaks],2))
        x = x + .025*self.pos[:x.shape[1]].to(x.dtype)
        for block in self.blocks:
            x = block(x,valid)
        mean = (x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
        pooled = self.gate(torch.cat((global_sum,maximum(peaks),mean,maximum(x)),1),context)
        return self.skip(pooled[:,:64])+self.head(pooled[:,64:])


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        self.base = AutoModelForSequenceClassification.from_pretrained(BASE, local_files_only=True, num_labels=2,
                                                                     dtype=torch.float32)
        self.lang = nn.Linear(self.base.config.hidden_size,13)
        self.gate = Gate(self.base.config.hidden_size)

    def forward(self, data, lengths, context):
        hidden = self.base.deberta(data.long(),attention_mask=data.ne(0).long()).last_hidden_state
        x = self.gate(self.base.pooler(hidden),context)
        z = self.base.classifier(self.base.dropout(x))
        return torch.cat([(z[:,1]-z[:,0])[:,None],self.lang(x)],1)


def make(arch):
    if arch == "student":
        return Student()
    if arch == "teacher":
        return Teacher()
    assert arch in ("cnn","transformer")
    return Sequence(arch == "cnn")


def ordered(v):
    if len(v)<2:
        return np.ones(1, np.int32)
    raw = np.frombuffer(v.lower(),np.uint8).astype(np.int32)
    grams = np.zeros((len(v)-1,4),np.int32)
    h = ((raw ^ (2166136261 & 65535))*403)&65535
    for j in range(1,min(len(v),5)):
        h = ((h[:-1]^raw[j:])*403)&65535
        grams[:len(h),j-1] = h+1
    return grams.ravel()


def encode(arch, items, tok=None):
    if arch != "teacher":
        for desc, v in items:
            yield (hash_ngrams(v,SPEC) if arch=="student" else ordered(v)),metadata(desc)
    else:
        ids = tok([v.decode("utf8","replace") for _,v in items], add_special_tokens=False,
                  truncation=False, verbose=False)["input_ids"]
        for (desc,_),tokens in zip(items,ids,strict=True):
            start = 0
            while True:
                yield np.asarray([tok.cls_token_id,*tokens[start:start+510],tok.sep_token_id],np.int32), metadata(desc)
                if start+510>=len(tokens):
                    break
                start += 446
