"""DeBERTa inside the shared framework, so that it trains on the same rows and faces the same referee as the small models.

It reads tokens instead of byte n-grams. Everything else (which rows, how often, padding, cutoffs) is the Student path's.
Only for offline use: one window costs it more than a whole request costs the small models.
"""
import hashlib
import multiprocessing as mp
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "transformer"))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import transformer  # noqa: F401  puts the folders of the other paths on the path
from common import WORK
from lib import CLASSES, DEVICE, Recipe, spread

OUT = WORK / "distill"
TOKENS = "microsoft/deberta-v3-xsmall"  # every DeBERTa-v3 size reads the same tokens
WINDOW, OVERLAP = 510, 64  # tokens, without the two special ones
WIDTHS = np.array([48, 128, 512])  # few groups: launching many small ones costs more than the padding
SCORE_WIDTHS = np.array([8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512])  # scoring has enough windows to fill each
TRAIN_WINDOWS = 12  # of one value per step
PLAIN_TOKENS = 30000  # steps with more recompute activations, which the base size could not hold in 94 GB


@dataclass(frozen=True)
class TeacherRecipe(Recipe):
    benign: str = "all"
    benign_per_epoch: int = 300000
    freq_power: float = 0.5
    batch: int = 256
    lr: float = 5e-5
    decay: float = 0.01
    drop: float = 0.0
    epochs: int = 3
    base: str = "microsoft/deberta-v3-xsmall"

    def model(self):
        return Deberta(self.base)

    def table(self, data, lengths, views):
        return Tokens(data, lengths, len(lengths) if views is None else len(views))


class Deberta(nn.Module):
    def __init__(self, base):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        self.base = AutoModelForSequenceClassification.from_pretrained(base, local_files_only=True, num_labels=2, dtype=torch.float32)
        self.lang = nn.Linear(self.base.config.hidden_size, CLASSES)

    def forward(self, ids):
        x = self.base.pooler(self.base.deberta(ids, attention_mask=(ids != 0).long()).last_hidden_state)
        z = self.base.classifier(self.base.dropout(x))
        return torch.cat([(z[:, 1] - z[:, 0])[:, None], self.lang(x)], 1)


def encode(job):
    global TOKENIZER
    from transformers import AutoTokenizer
    if "TOKENIZER" not in globals():
        TOKENIZER = AutoTokenizer.from_pretrained(TOKENS, local_files_only=True)
    texts = [v.decode("utf8", "replace") for v in job]
    ids = TOKENIZER(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    return np.array([len(x) for x in ids]), np.concatenate([np.asarray(x, np.int32) for x in ids])


def tokens(data, lengths, n):
    """Token ids of the first `n` values. Kept on disk, since millions of values take minutes."""
    used = int(lengths[:n].sum())
    name = hashlib.sha256(np.ascontiguousarray(data[:used]).tobytes() + lengths[:n].tobytes()).hexdigest()[:16]
    path = OUT / f"tokens/{name}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ends = lengths[:n].cumsum()
        jobs = ([data[ends[i] - lengths[i] : ends[i]].tobytes() for i in range(a, min(a + 2000, n))] for a in range(0, n, 2000))
        with mp.get_context("forkserver").Pool(24) as pool:
            sizes, ids = zip(*pool.imap(encode, jobs))
        with path.with_suffix(".part").open("wb") as f:
            np.savez(f, sizes=np.concatenate(sizes), ids=np.concatenate(ids))
        path.with_suffix(".part").rename(path)
    with np.load(path) as f:
        return f["sizes"], f["ids"]


class Tokens:
    """Same interface as `lib.Values`."""

    def __init__(self, data, lengths, n):
        sizes, ids = tokens(data, lengths, n)
        starts = sizes.cumsum() - sizes
        stride = WINDOW - OVERLAP
        self.counts = 1 + -(-np.maximum(sizes - WINDOW, 0) // stride)
        self.first = self.counts.cumsum() - self.counts
        owner = np.repeat(np.arange(n), self.counts)
        offset = (np.arange(len(owner)) - self.first[owner]) * stride
        self.size = np.minimum(sizes[owner] - offset, WINDOW)
        self.start = torch.as_tensor(starts[owner] + offset, device=DEVICE)
        self.flat = F.pad(torch.as_tensor(ids, device=DEVICE), (0, WINDOW))

    def run(self, model, windows, budget, save=False):
        """Scores of windows, in rectangles of similar length. `budget`: tokens per rectangle."""
        size = self.size[windows] + 2
        widths = WIDTHS if model.training else SCORE_WIDTHS
        width = widths[np.searchsorted(widths, size)]
        order = np.argsort(width, kind="stable")
        out = []
        for w in np.unique(width):
            rows = order[width[order] == w]
            for part in np.array_split(rows, -(-len(rows) * w // budget)):
                lens = torch.as_tensor(size[part] - 2, device=DEVICE)[:, None]
                at = torch.arange(w, device=DEVICE)[None]
                x = self.flat[self.start[torch.as_tensor(windows[part], device=DEVICE)][:, None] + (at - 1).clamp_min(0)].long()
                x = torch.where(at == 0, 1, torch.where(at <= lens, x, torch.where(at == lens + 1, 2, 0)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = checkpoint(model, x, use_reentrant=False) if save else model(x)
                out.append(z.float())
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        return torch.cat(out)[torch.as_tensor(back, device=DEVICE)]

    def forward(self, model, ids, drop=0.0):
        counts = self.counts[ids]
        owner = np.repeat(np.arange(len(ids)), counts)
        nth = np.arange(len(owner)) - (counts.cumsum() - counts)[owner]
        if model.training and counts.max() > TRAIN_WINDOWS:
            keep = nth < TRAIN_WINDOWS
            owner, nth = owner[keep], nth[keep]
        windows = self.first[ids][owner] + nth
        z = self.run(model, windows, 1 << 14, save=model.training and self.size[windows].sum() > PLAIN_TOKENS)
        at = torch.as_tensor(owner, device=DEVICE)
        return torch.full((len(ids), z.shape[1]), -torch.inf, device=DEVICE).scatter_reduce(
            0, at[:, None].expand_as(z), z, "amax", include_self=False)

    @torch.inference_mode()
    def score(self, model, ids):
        model.eval()
        counts = self.counts[ids]
        windows = spread(torch.as_tensor(self.first[ids]), torch.as_tensor(counts)).numpy()
        order = np.argsort(self.size[windows], kind="stable")
        z = np.empty(len(windows), np.float32)
        for part in np.array_split(order, len(order) // 20000 + 1):
            z[part] = self.run(model, windows[part], 1 << 17)[:, 0].cpu().numpy()
        return np.maximum.reduceat(z, counts.cumsum() - counts)
