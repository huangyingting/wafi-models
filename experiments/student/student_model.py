"""Student recipe: byte n-gram model, training loop and the referee that compares two recipes."""
import json
import sys
from pathlib import Path
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import OUT

CLASSES = 13
BUDGETS = (0.001, 0.005)
# One benign value counts as at most this many false alarms, however many requests repeat it. `None` counts every
# request: that is the real false alarm rate and the only result to quote. The capped scores are for comparing two
# recipes, because a single value sent by 269 requests can otherwise move the cutoff alone. The cap has no natural
# value and changes the score a lot, so a new champion must not lose under any of them.
REPEATS = 10
CAPS = (3, 10, 30, None)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Recipe:
    """Defaults reproduce `input512/student_raw`, the starting champion."""

    # data
    benign: str = "base"  # base: one field per sampled request; all: every benign field
    benign_per_epoch: int = 0  # 0: every row
    hard_share: float = 0.0  # share of each epoch's benign rows that are the current worst false alarms
    freq_power: float = 0.0  # draw a benign value in proportion to (requests that sent it) ** power
    length_power: float = 0.0  # and to (its length, at least 64) ** power; needs freq_power
    attack_repeat: int = 1
    class_power: float = 0.0  # repeat attacks of a class by (largest class / class size) ** power
    source_power: float = 0.0  # draw attacks of a source in proportion to (its size) ** (1 - power); their total stays the same
    repeat_cap: int = 8
    augment: float = 0.0  # chance that a row is replaced by one of its rewritten copies
    copies: str = "augmented"  # file with the copies
    plain_last: int = 0  # the last epochs train on the original values only
    even_copies: bool = False  # replace attacks no more often than benign rows, of which only some have copies
    # features
    window: int = 512
    overlap: int = 256
    lowercase: bool = True
    shape: bool = False  # add n-grams of a copy with digits and letters of long tokens folded
    shape_diff: bool = False  # of those, keep only n-grams that folding changed; the others repeat an ordinary n-gram
    views: bool = False  # also score decoded copies
    view_limit: int = 0  # skip decoded copies longer than this; 0: no limit
    min_n: int = 2
    max_n: int = 5
    buckets: int = 65536
    # model
    dim: int = 64
    hidden: int = 96
    # training
    epochs: int = 3
    batch: int = 512
    lr: float = 0.004
    decay: float = 1e-4
    drop: float = 0.4
    focal: float = 1.0
    aux: float = 0.3
    smooth: float = 0.0
    attack_weight: float = 1.0
    ema: float = 0.0

    @classmethod
    def load(cls, path, **changes):
        doc = json.loads(path.read_text())["recipe"]
        kinds = {f.name: type(f.default) for f in fields(cls)}
        for k, v in changes.items():
            doc[k] = (v in (True, "true", "1")) if kinds[k] is bool else kinds[k](v)
        return cls(**doc)

    dump = asdict

    def model(self):
        return Student(self)

    def table(self, data, lengths, views):
        return Values(data, lengths, self, views)

    def data(self):
        return Data(self)


class Student(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.emb = nn.Embedding(r.buckets, r.dim)
        nn.init.normal_(self.emb.weight, std=0.01)
        self.fc1 = nn.Linear(2 * r.dim, r.hidden)
        self.fc2 = nn.Linear(r.hidden, 1 + CLASSES)
        self.skip = nn.Linear(2 * r.dim, 1 + CLASSES, bias=False)

    def forward(self, grams, lens):
        pos = lens.cumsum(0) - lens
        total = F.embedding_bag(grams, self.emb.weight, pos, mode="sum") / lens.clamp_min(1).sqrt()[:, None]
        x = torch.cat([total, F.embedding_bag(grams, self.emb.weight, pos, mode="max")], 1)
        return self.fc2(F.silu(self.fc1(x))) + self.skip(x)


def spread(starts, lens):
    ends = lens.cumsum(0)
    return torch.arange(int(ends[-1]), device=lens.device) + torch.repeat_interleave(starts - ends + lens, lens)


def fold_shapes(data, starts, lens, chunk=1 << 26):
    """Digits become 0 and, inside tokens of 12 or more that mix letters and digits, letters become x."""
    out = data.clone()
    edge = torch.zeros(len(data) + 1, dtype=torch.bool, device=data.device)
    edge[starts] = True
    ends = (starts + lens).cpu().numpy()
    lo = 0
    while lo < ends[-1]:
        hi = int(ends[max(np.searchsorted(ends, lo + chunk, "right") - 1, np.searchsorted(ends, lo, "right"))])
        part = data[lo:hi]
        digit = (part >= 48) & (part <= 57)
        alpha = ((part | 32) >= 97) & ((part | 32) <= 122)
        word = digit | alpha
        token = (word & (~F.pad(word, (1, 0))[:-1] | edge[lo:hi])).cumsum(0, dtype=torch.int32)
        token = torch.where(word, token, 0)
        n = int(token.max()) + 1
        size = torch.bincount(token, minlength=n)
        digits = torch.bincount(token[digit], minlength=n)
        random = (size >= 12) & (digits >= 2) & (digits < size)
        random[0] = False
        out[lo:hi][digit] = 48
        out[lo:hi][alpha & random[token]] = 120
        lo = hi
    return out


class Values:
    """A byte table on the device. Cuts values into windows and hashes n-grams when asked."""

    def __init__(self, data, lengths, r, views=None):
        self.r = r
        starts = lengths.cumsum() - lengths
        n = len(lengths) if views is None else len(views)
        blocks = [np.arange(n)]
        owners = [np.arange(n)]
        if views is not None and r.views:
            use = (lengths[n : n + views.sum()] <= r.view_limit) | (r.view_limit == 0)
            blocks.append(np.arange(n, n + views.sum())[use])
            owners.append(np.repeat(np.arange(n), views)[use])
        ids, owner = np.concatenate(blocks), np.concatenate(owners)
        size = lengths[ids]
        stride = r.window - r.overlap
        steps = -(-np.maximum(size - r.window, 0) // stride)
        k = np.repeat(np.arange(len(ids)), steps + 1)
        nth = np.arange(len(k)) - np.repeat((steps + 1).cumsum() - steps - 1, steps + 1)
        offset = np.where(nth == steps[k], np.maximum(size[k] - r.window, 0), nth * stride)
        order = np.argsort(owner[k], kind="stable")
        k, offset = k[order], offset[order]
        self.counts = np.bincount(owner[k], minlength=n)
        self.first = self.counts.cumsum() - self.counts
        put = lambda a: torch.tensor(a, device=DEVICE)
        self.start = put(starts[ids[k]] + offset)
        self.size = put(np.minimum(size[k], r.window))
        self.width = np.minimum(size, r.window)
        raw = F.pad(put(data), (0, r.max_n))
        lower = torch.where((raw >= 65) & (raw <= 90), raw + 32, raw)
        self.tables = [(2166136261, lower if r.lowercase else raw)]
        if r.shape:
            self.tables.append((84696351, fold_shapes(lower, put(starts), put(lengths))))

    def grams(self, windows, drop=0.0):
        r = self.r
        lens = self.size[windows]
        at = spread(self.start[windows], lens)
        bag = torch.repeat_interleave(torch.arange(len(lens), device=DEVICE), lens)
        left = (self.start[windows] + lens)[bag] - at
        out = []
        for seed, table in self.tables:
            h = torch.full((len(at),), seed, dtype=torch.int64, device=DEVICE)
            new = torch.full((len(at),), not r.shape_diff or table is self.tables[0][1], device=DEVICE)
            for n in range(1, r.max_n + 1):
                h = ((h ^ table[at + n - 1]) * 16777619) & 0xFFFFFFFF
                new = new | (table[at + n - 1] != self.tables[0][1][at + n - 1])
                if n >= r.min_n:
                    out.append(torch.where(new & (left >= n), (h ^ h >> 16 if r.buckets > 65536 else h) & (r.buckets - 1), -1))
        x = torch.stack(out, 1)
        keep = x >= 0
        if drop:
            keep &= torch.rand(x.shape, device=DEVICE) >= drop
        return x[keep], torch.bincount(bag, weights=keep.sum(1).float(), minlength=len(lens)).long()

    def forward(self, model, ids, drop=0.0):
        counts = torch.as_tensor(self.counts[ids], device=DEVICE)
        windows = spread(torch.as_tensor(self.first[ids], device=DEVICE), counts)
        owner = torch.repeat_interleave(torch.arange(len(ids), device=DEVICE), counts)
        z = model(*self.grams(windows, drop))
        return torch.full((len(ids), z.shape[1]), -torch.inf, device=DEVICE).scatter_reduce(
            0, owner[:, None].expand_as(z), z, "amax", include_self=False)

    @torch.inference_mode()
    def score(self, model, ids):
        """Score of each value. Packs by window count so that huge bodies do not share a batch."""
        model.eval()
        out = torch.empty(len(ids), device=DEVICE)
        order = np.argsort(self.counts[ids], kind="stable")
        total = self.counts[ids][order].cumsum()
        for part in np.split(order, np.flatnonzero(np.diff(total // 6000)) + 1):
            out[torch.as_tensor(part, device=DEVICE)] = self.forward(model, ids[part])[:, 0]
        return out.cpu().numpy()


class Data:
    def __init__(self, r, smoke=False):
        self.r = r
        with np.load(OUT / "train.npz") as f:
            t = dict(f)
        with np.load(OUT / "exam.npz") as f:
            self.exam = e = dict(f)
        self.t = t
        data, lengths, views = t["data"], t["lengths"], t["views"]
        keep = t["base"] | (t["label"] == 1) if r.benign == "base" else np.ones(len(t["label"]), bool)
        self.rows = np.flatnonzero(keep)
        self.copies = None
        if r.augment:
            with np.load(OUT / f"{r.copies}.npz") as f:
                extra = dict(f)
            # Rewritten copies go in front of the decoded views, so a value id still names one value.
            n = len(views)
            cut = lengths[:n].sum()
            data = np.concatenate([data[:cut], extra["data"], data[cut:]])
            lengths = np.concatenate([lengths[:n], extra["lengths"], lengths[n:]])
            views = np.concatenate([views, np.zeros(len(extra["lengths"]), views.dtype)])
            self.copies = extra["first"] + np.where(extra["count"] > 0, n, 0), extra["count"]
            share = (extra["count"][t["label"] == 0] > 0).mean() if r.even_copies else 1
            self.copy_chance = r.augment * np.where(t["label"] == 1, share, 1)
        self.train = r.table(data, lengths, views)
        self.val = r.table(e["data"], e["lengths"], e["views"])
        self.y = torch.as_tensor(t["label"], dtype=torch.float32, device=DEVICE)
        if hasattr(self.train, "label"):
            self.train.label(t, lengths, views, extra if r.augment else None)
        mask = torch.as_tensor(t["mask"], device=DEVICE)
        self.lang = (mask[:, None] >> torch.arange(CLASSES, device=DEVICE) & 1).float()
        per_class = np.array([(t["mask"] >> c & 1).sum() for c in range(CLASSES)])
        weight = (per_class.max() / per_class) ** r.class_power
        bits = t["mask"][:, None] >> np.arange(CLASSES) & 1
        self.repeat = np.minimum((bits * weight).max(1), r.repeat_cap) * r.attack_repeat
        if r.source_power:
            attack = t["label"] == 1
            _, which, n = np.unique(t["source"][attack], return_inverse=True, return_counts=True)
            share = n[which] ** -r.source_power
            self.repeat[attack] *= np.minimum(share * len(share) / share.sum(), r.repeat_cap)

    def epoch(self, rng, rows, hard, copies=True):
        """Row numbers and value numbers of one epoch."""
        r, t = self.r, self.t
        attack, benign = rows[t["label"][rows] == 1], rows[t["label"][rows] == 0]
        want = self.repeat[attack]
        attack = np.repeat(attack, (want + rng.random(len(want))).astype(int))
        if r.benign_per_epoch and r.benign_per_epoch < len(benign):
            n_hard = int(r.benign_per_epoch * r.hard_share) if hard is not None else 0
            if r.freq_power:
                edges = (t["freq"][benign].clip(1) ** r.freq_power * (t["lengths"][t["value"][benign]].clip(64) / 64) ** r.length_power).cumsum()
                pick = benign[np.searchsorted(edges, rng.random(r.benign_per_epoch - n_hard) * edges[-1], "right").clip(max=len(benign) - 1)]
            else:
                pick = rng.choice(benign, r.benign_per_epoch - n_hard, replace=False)
            benign = np.concatenate([pick, hard[:n_hard]]) if n_hard else pick
        ids = np.concatenate([attack, benign])
        rng.shuffle(ids)
        value = t["value"][ids].copy()
        if self.copies and copies:
            first, count = self.copies
            swap = (count[ids] > 0) & (rng.random(len(ids)) < self.copy_chance[ids])
            value[swap] = first[ids[swap]] + (rng.random(swap.sum()) * count[ids[swap]]).astype(int)
        return ids, value

    def loss(self, z, rows, values):
        """Outputs of a batch against the labels. `rows` is on the device, `values` are the numbers of the values that were read."""
        r, y = self.r, self.y[rows]
        bce = F.binary_cross_entropy_with_logits(z[:, 0], y * (1 - 2 * r.smooth) + r.smooth, reduction="none")
        if r.focal:
            bce = (1 - torch.exp(-bce)) ** r.focal * bce
        return (bce * (1 + (r.attack_weight - 1) * y)).mean() + r.aux * F.binary_cross_entropy_with_logits(z[:, 1:], self.lang[rows])


def train(data, seed, fold=None, log=None):
    """One model. `fold` removes the attacks of one group of sources."""
    r, t = data.r, data.t
    data.fold = fold
    torch.manual_seed(seed)
    model = r.model().to(DEVICE)
    rows = data.rows if fold is None else data.rows[t["fold"][data.rows] != fold]
    opt = torch.optim.AdamW(model.parameters(), lr=r.lr, weight_decay=r.decay, fused=True)
    size = len(data.epoch(np.random.default_rng(0), rows, None)[0])
    steps = (size + r.batch - 1) // r.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=r.lr, total_steps=r.epochs * steps + 2, pct_start=0.1)
    average = {k: v.clone() for k, v in model.state_dict().items()} if r.ema else None
    hard = None
    done = 0
    for epoch in range(r.epochs):
        rng = np.random.default_rng(seed * 100 + epoch)
        if r.hard_share and epoch:
            pool = rows[t["label"][rows] == 0]
            hard = pool[np.argsort(-data.train.score(model, t["value"][pool]), kind="stable")]
        ids, value = data.epoch(rng, rows, hard, epoch < r.epochs - r.plain_last)
        model.train()
        total = torch.zeros((), device=DEVICE)
        for part in np.array_split(np.arange(len(ids)), steps):
            z = data.train.forward(model, value[part], r.drop)
            at = torch.as_tensor(ids[part], device=DEVICE)
            loss = data.loss(z, at, value[part])
            if hasattr(model, "extra_loss"):
                loss = loss + model.extra_loss(data.y[at])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            done += 1
            if average:
                rate = min(r.ema, done / (done + 10))
                for k, v in model.state_dict().items():
                    average[k].lerp_(v, 1 - rate)
            total += loss.detach()
        if log:
            log(f"seed {seed} fold {fold} epoch {epoch + 1} rows {len(ids)} loss {total.item() / steps:.5f}")
    if average:
        model.load_state_dict(average)
    return model


def by_request(scores, fields, counts):
    """Largest field score of each request. A request without fields scores -inf."""
    out = np.full(len(counts), -np.inf, np.float32)
    np.maximum.at(out, np.repeat(np.arange(len(counts)), counts), scores[fields])
    return out


def exam_scores(data, model):
    """Largest field score of each validation request, and the largest one among its fields over 512 bytes."""
    e = data.exam
    scores = data.val.score(model, np.arange(len(e["views"])))
    long = np.where(e["lengths"][: len(scores)] > 512, scores, -np.inf)
    return by_request(scores, e["fields"], e["counts"]), by_request(long, e["fields"], e["counts"])


def holdout_scores(data, model, fold):
    t = data.t
    used = np.unique(t["hold_fields"])
    scores = np.full(len(t["views"]), np.nan, np.float32)
    scores[used] = data.train.score(model, used)
    return np.where(t["hold_fold"] == fold, by_request(scores, t["hold_fields"], t["hold_counts"]), np.nan)


class Referee:
    """Scores one half of validation plus the source holdout, and compares two recipes on the same requests."""

    def __init__(self, confirm=False):
        names = ("label", "mask", "source", "group", "ok", "confirm", "target", "longest", "novel", "uid")
        with np.load(OUT / "exam.npz") as f:
            e = {k: f[k] for k in names}
        with np.load(OUT / "train.npz") as f:
            self.h = {k: f["hold_" + k] for k in ("mask", "source", "group", "fold", "target")}
        use = e["ok"] & (e["confirm"] == int(confirm))
        self.benign = np.flatnonzero(use & (e["label"] == 0))
        self.attack = np.flatnonzero(use & (e["label"] == 1))
        self.e = e
        self.bg = np.unique(e["group"][self.benign], return_inverse=True)[1]
        self.weight = [self.class_weight(e["mask"][self.attack]), self.class_weight(self.h["mask"])]
        self.ag = [np.unique(g, return_inverse=True)[1] for g in (e["group"][self.attack], self.h["group"])]

    @staticmethod
    def class_weight(mask):
        bits = (mask[:, None] >> np.arange(CLASSES) & 1).astype(float)
        return bits / bits.sum(0)

    @staticmethod
    def alarm_weight(benign, cap=REPEATS):
        """Requests decided by the same value have the same score. Together they weigh at most `cap`."""
        if cap is None:
            return np.ones(len(benign))
        _, which, n = np.unique(benign, return_inverse=True, return_counts=True)
        return np.minimum(1, cap / n)[which]

    @classmethod
    def cutoff(cls, benign, budget, cap=REPEATS, key=None):
        """Lowest score whose alarms stay within the budget. Alarms are scores strictly above it."""
        order = np.argsort(-benign, kind="stable")
        total = cls.alarm_weight(benign if key is None else key, cap)[order].cumsum()
        return benign[order][np.searchsorted(total, budget * len(benign), "right")]

    def hits(self, run, budget, cap=REPEATS):
        """`run`: val scores of the full model, val scores of 3 fold models, holdout scores.

        A request model never repeats a score, so its run also has `key`, the field score that tells repeated values.
        """
        key = run["key"][self.benign] if "key" in run else None
        cut = self.cutoff(run["val"][self.benign], budget, cap, key)
        cuts = np.array([self.cutoff(run["val_fold"][k][self.benign], budget, cap, key) for k in range(3)])
        return run["val"][self.attack] > cut, run["hold"] > cuts[self.h["fold"]], cut

    def report(self, run):
        """Every request counts in the main figures. `caps` holds the composite score under each cap."""
        caps = {str(c): self.figures(run, c)["score"] for c in CAPS}
        return dict(self.figures(run, None), caps=caps)

    def figures(self, run, cap):
        e, h = self.e, self.h
        out, macro = {}, []
        for b in BUDGETS:
            seen, hold, cut = self.hits(run, b, cap)
            alarm = run["val"][self.benign] > cut
            per = [100 * self.weight[0].T @ seen, 100 * self.weight[1].T @ hold]
            macro += [per[0].mean(), per[1].mean()]
            source = e["source"][self.attack]
            new = np.isin(source, ("internet_noise", "indonesia_web_logs", "http_tarpit"))
            long, long_benign = e["target"][self.attack] > 512, e["longest"][self.benign] > 512
            # Only alarms raised by a long field. A long request often alarms because of a short value next to it.
            long_alarm = run["val_long"][self.benign] > cut
            real = e["source"][self.benign] == "openappsec_legit"
            pct = lambda x: round(100 * float(x.mean()), 3)
            out[str(b)] = dict(
                select_macro=pct(per[0] / 100), holdout_macro=pct(per[1] / 100), detected=pct(seen), new_source=pct(seen[new]),
                novel=pct(seen[e["novel"][self.attack]]), long_miss=pct(~seen[long]), hold_detected=pct(hold),
                hold_long_miss=pct(~hold[h["target"] > 512]), long_benign_alarm=pct(long_alarm[long_benign]), long_request_alarm=pct(alarm[long_benign]), real_site_alarm=pct(alarm[real]),
                other_alarm=pct(alarm[~real]), alarm=pct(alarm), select_class=per[0].round(1).tolist(), holdout_class=per[1].round(1).tolist())
        return dict(score=round(float(np.mean(macro)), 3), **out)

    def parts(self, run, draws, cap):
        """The composite score on bootstrap draws of whole groups; cutoffs are set again on every draw."""
        bw, aw, hw = draws
        total = 0
        sets = [(run["val"][self.benign], run["val"][self.attack], self.weight[0].mean(1), aw, self.ag[0], None)]
        for k in range(3):
            sets.append((run["val_fold"][k][self.benign], run["hold"], self.weight[1].mean(1), hw, self.ag[1], self.h["fold"] == k))
        for benign, attack, weight, draw, group, pick in sets:
            order = np.argsort(-benign, kind="stable")
            above = (bw[:, self.bg[order]] * self.alarm_weight(run["key"][self.benign] if "key" in run else benign, cap)[order]).cumsum(1)
            size = bw @ np.bincount(self.bg)
            for b in BUDGETS:
                cut = benign[order][np.array([np.searchsorted(a, b * n, "right") for a, n in zip(above, size)])]
                if pick is not None:
                    attack_, weight_, group_ = attack[pick], weight[pick], group[pick]
                else:
                    attack_, weight_, group_ = attack, weight, group
                w = draw[:, group_] * weight_
                total = total + 100 * ((attack_[None] > cut[:, None]) * w).sum(1) / len(BUDGETS) / 2
        return total

    def compare(self, new, old, reps=200):
        """Paired difference of the capped composite score, and its interval when every request counts. Lists hold one run per seed."""
        rng = np.random.default_rng(7)
        draw = lambda n: rng.multinomial(n, np.full(n, 1 / n), reps).astype(np.float32)
        draws = draw(self.bg.max() + 1), draw(self.ag[0].max() + 1), draw(self.ag[1].max() + 1)
        interval = lambda cap: np.round(np.percentile(np.mean(
            [self.parts(a, draws, cap) - self.parts(b, draws, cap) for a, b in zip(new, old, strict=True)], 0), [2.5, 97.5]), 3).tolist()
        point = [self.figures(a, REPEATS)["score"] - self.figures(b, REPEATS)["score"] for a, b in zip(new, old, strict=True)]
        return dict(delta=round(float(np.mean(point)), 3), per_seed=np.round(point, 3).tolist(), ci95=interval(REPEATS), strict_ci95=interval(None))
