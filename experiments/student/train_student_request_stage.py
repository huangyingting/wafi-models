"""Second stage: judge a whole request from the field vectors of a trained Student.

    train_student_request_stage.py STUDENT_RUN NAME --seed 1

The Student stays frozen. Each field gives its strongest hidden values and outputs, plus its slot and name; names are
hidden in 30% of training requests. Requests from different sources also differ in their headers, so this stage can learn
where a request came from. Two checks on held-out attack requests measure that:
- `stripped` removes the attack values. What is still flagged was not flagged because of the attack.
- `moved` puts only the attack values into a random benign validation request. What is no longer flagged needed its context.
`--move P` does the same in training: a share P of the attack requests get the other fields of a random benign request.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import OUT
from student_model import DEVICE, Recipe, Referee, Student, by_request
from train_student import RUNS, data_id, show

NAMES = 4096
LIMIT = 192  # fields per request in training; scoring uses all


class Encoder(Student):
    @property
    def size(self):
        return 14 + self.fc1.out_features

    def forward(self, grams, lens):
        pos = lens.cumsum(0) - lens
        total = F.embedding_bag(grams, self.emb.weight, pos, mode="sum") / lens.clamp_min(1).sqrt()[:, None]
        x = torch.cat([total, F.embedding_bag(grams, self.emb.weight, pos, mode="max")], 1)
        h = F.silu(self.fc1(x))
        return torch.cat([self.fc2(h) + self.skip(x), h], 1)


@torch.inference_mode()
def encode(model, values, ids):
    """Vectors of the values `ids`, in a table indexed by value id."""
    where = np.full(len(values.counts), -1)
    where[ids] = np.arange(len(ids))
    out = torch.empty((len(ids), model.size), dtype=torch.float16, device=DEVICE)
    order = np.argsort(values.counts[ids], kind="stable")
    size, pack = (values.bytes, 1 << 20) if hasattr(values, "bytes") else (values.counts, 6000)
    for part in np.split(order, np.flatnonzero(np.diff(size[ids][order].cumsum() // pack)) + 1):
        out[torch.as_tensor(part, device=DEVICE)] = values.forward(model, ids[part]).half()
    return out, where


class Pool(nn.Module):
    def __init__(self, width, dim=64, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.inp = nn.Linear(width, dim)
        self.slot, self.name = nn.Embedding(64, dim), nn.Embedding(NAMES, dim)
        nn.init.normal_(self.slot.weight, std=0.02)
        nn.init.normal_(self.name.weight, std=0.02)
        self.att = nn.Linear(dim, heads)
        self.out = nn.Sequential(nn.Linear(dim * (heads + 1), dim), nn.SiLU(), nn.Dropout(0.1), nn.Linear(dim, 1))

    def forward(self, h, slot, name, owner, n, hide=None):
        place = self.slot(slot) + self.name(name)
        if hide is not None:
            place = place.masked_fill(hide[owner][:, None], 0)
        x = F.silu(self.inp(self.norm(h)) + place)
        a = self.att(x)
        top = torch.full((n, a.shape[1]), -torch.inf, device=h.device).scatter_reduce(0, owner[:, None].expand_as(a), a, "amax")
        w = (a - top[owner]).exp()
        w = w / torch.zeros_like(top).index_add(0, owner, w)[owner]
        pooled = torch.zeros((n, a.shape[1], x.shape[1]), device=h.device).index_add(0, owner, w[:, :, None] * x[:, None])
        peak = torch.full((n, x.shape[1]), -torch.inf, device=h.device).scatter_reduce(0, owner[:, None].expand_as(x), x, "amax")
        local = torch.full((n,), -torch.inf, device=h.device).scatter_reduce(0, owner, h[:, 0], "amax")
        return self.out(torch.cat([pooled.flatten(1), peak], 1))[:, 0] + local


class Requests:
    def __init__(self, split, keep, attack_value=None):
        with np.load(OUT / f"pool/{split}.npz") as f:
            p = {k: f[k] for k in ("counts", "fields", "slots", "names", "strings", "label", "uid", "group", "source")}
        hashed = np.array([hash_name(s) for s in p["strings"]])
        kinds = np.unique(p["slots"], return_inverse=True)[1]
        keep = np.flatnonzero(keep(p))
        first = p["counts"].cumsum() - p["counts"]
        self.counts = p["counts"][keep]
        at = np.repeat(first[keep] - self.counts.cumsum() + self.counts, self.counts) + np.arange(self.counts.sum())
        self.value, self.slot, self.name = p["fields"][at], kinds[at].clip(max=63), hashed[p["names"][at]]
        self.first = self.counts.cumsum() - self.counts
        for k in ("label", "uid", "group", "source"):
            setattr(self, k, p[k][keep])
        self.mark = np.zeros(len(self.value), bool) if attack_value is None else attack_value[self.value] & np.repeat(self.label == 1, self.counts)
        self.benign = np.flatnonzero((self.label == 0) & (self.counts > 0))

    def batch(self, ids, rng=None, move=0.0):
        n = self.counts[ids]
        owner = np.repeat(np.arange(len(ids)), n)
        at = np.repeat(self.first[ids] - n.cumsum() + n, n) + np.arange(n.sum())
        if move:
            go = np.flatnonzero((self.label[ids] == 1) & (rng.random(len(ids)) < move))
            keep = self.mark[at] | ~np.isin(owner, go)
            at, owner = at[keep], owner[keep]
            more, host = self.batch(rng.choice(self.benign, len(go)))
            at, owner = np.concatenate([at, more]), np.concatenate([owner, go[host]])
            n = np.bincount(owner, minlength=len(ids))
        if rng is not None and n.max() > LIMIT:
            keep = self.mark[at] | (rng.random(len(at)) < (LIMIT / np.maximum(n, 1))[owner])
            at, owner = at[keep], owner[keep]
        return at, owner


def hash_name(text):
    h = 2166136261
    for b in str(text).lower().encode("utf8", "replace"):
        h = (h ^ b) * 16777619 & 0xFFFFFFFF
    return h % NAMES


def fit(reqs, table, where, rows, seed, move, hide, epochs=4, size=512):
    torch.manual_seed(seed)
    net = Pool(table.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True)
    steps = -(-len(rows) // size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.001, total_steps=epochs * steps, pct_start=0.1)
    put = lambda a: torch.as_tensor(a, device=DEVICE)
    for epoch in range(epochs):
        rng = np.random.default_rng(seed * 100 + epoch)
        total = 0
        for part in np.array_split(rng.permutation(rows), steps):
            at, owner = reqs.batch(part, rng, move)
            z = net(table[put(where[reqs.value[at]])].float(), put(reqs.slot[at]), put(reqs.name[at]), put(owner), len(part),
                    torch.rand(len(part), device=DEVICE) < hide)
            loss = F.binary_cross_entropy_with_logits(z, put(reqs.label[part]).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            total += loss.detach()
        print("epoch", epoch + 1, "loss", round(float(total) / steps, 5), flush=True)
    return net.eval()


@torch.inference_mode()
def judge(net, reqs, table, where, skip=None, hide=False):
    """Score of each request. `skip` marks values to leave out."""
    out = np.full(len(reqs.counts), -np.inf, np.float32)
    put = lambda a: torch.as_tensor(a, device=DEVICE)
    todo = np.flatnonzero(reqs.counts)
    for part in np.split(todo, np.flatnonzero(np.diff(reqs.counts[todo].cumsum() // 50_000)) + 1):
        at, owner = reqs.batch(part)
        if skip is not None:
            keep = ~skip[reqs.value[at]]
            at, owner = at[keep], owner[keep]
        if len(at):
            z = net(table[put(where[reqs.value[at]])].float(), put(reqs.slot[at]), put(reqs.name[at]), put(owner), len(part),
                    torch.ones(len(part), dtype=torch.bool, device=DEVICE) if hide else None).cpu().numpy()
            has = np.bincount(owner, minlength=len(part)) > 0
            out[part[has]] = z[has]
    return out


@torch.inference_mode()
def judge_moved(net, reqs, table, where, attacks, hosts, htable, hwhere, rows, hide=False):
    """Score of each attack request after its attack values move into the benign request at the same position of `rows`."""
    out = np.empty(len(attacks), np.float32)
    put = lambda a: torch.as_tensor(a, device=DEVICE)
    for part in np.array_split(np.arange(len(attacks)), -(-len(attacks) // 500)):
        at, owner = reqs.batch(attacks[part])
        at, owner = at[reqs.mark[at]], owner[reqs.mark[at]]
        bt, host = hosts.batch(rows[part])
        h = torch.cat([table[put(where[reqs.value[at]])], htable[put(hwhere[hosts.value[bt]])]]).float()
        join = lambda a, b: put(np.concatenate([a, b]))
        out[part] = net(h, join(reqs.slot[at], hosts.slot[bt]), join(reqs.name[at], hosts.name[bt]), join(owner, host), len(part),
                        torch.ones(len(part), dtype=torch.bool, device=DEVICE) if hide else None).cpu().numpy()
    return out


def main(kind=Recipe, encoder=Encoder, runs=RUNS):
    p = argparse.ArgumentParser()
    p.add_argument("student")
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--benign", type=int, default=150_000)
    p.add_argument("--move", type=float, default=0.0)
    p.add_argument("--hide", type=float, default=0.3, help="share of training requests without slots and names; 1 also hides them in use")
    p.add_argument("--memory", type=float, default=0.2)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(a.memory)
    with np.load(runs / a.student / f"seed{a.seed}.npz") as f:
        assert str(f["data_id"]) == data_id()
        recipe, old = kind(**json.loads(str(f["recipe"]))), {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
    with np.load(OUT / "train.npz") as f:
        t = {k: f[k] for k in ("data", "lengths", "views", "value", "label", "hold_source", "hold_group", "hold_fold", "hold_counts", "hold_fields")}
    with np.load(OUT / "exam.npz") as f:
        e = {k: f[k] for k in ("data", "lengths", "views", "uid")}
    attack_value = np.zeros(len(t["views"]), bool)
    attack_value[t["value"][t["label"] == 1]] = True
    usable = np.zeros(len(t["views"]), bool)
    usable[t["value"]] = True
    folds = json.loads((OUT / "data.json").read_text())["folds"]
    rng = np.random.default_rng(5)

    def keep(p):
        """Attack requests with a labelled training value, and a sample of benign requests whose values may all train."""
        owner = np.repeat(np.arange(len(p["counts"])), p["counts"])
        n = len(p["counts"])
        marked = np.bincount(owner, weights=attack_value[p["fields"]], minlength=n) > 0
        clean = np.bincount(owner, weights=~usable[p["fields"]], minlength=n) == 0
        good = (p["label"] == 0) & clean & (p["counts"] > 0)
        good &= rng.random(n) < a.benign / good.sum()
        return good | (p["label"] == 1) & marked

    train, val = Requests("train", keep, attack_value), Requests("val", lambda p: np.ones(len(p["counts"]), bool))
    assert (val.uid == e["uid"]).all()
    fold = np.array([folds.get(s, -1) for s in train.source])
    fold[train.label == 0] = -1
    print("requests", len(train.label), "attacks", int(train.label.sum()), "fields", len(train.value), flush=True)
    # The holdout exam in the order of `train.npz`.
    key = lambda fields: hash(np.unique(fields).tobytes())
    tv, vv = recipe.table(t["data"], t["lengths"], t["views"]), recipe.table(e["data"], e["lengths"], e["views"])
    used = np.unique(np.concatenate([train.value, t["hold_fields"]]))
    hold_first = t["hold_counts"].cumsum() - t["hold_counts"]
    exam_key = [(key(t["hold_fields"][s : s + n]), g) for s, n, g in zip(hold_first, t["hold_counts"], t["hold_group"])]
    position = {}
    for i in np.flatnonzero(fold >= 0):
        position.setdefault((key(train.value[train.first[i] : train.first[i] + train.counts[i]]), train.group[i]), i)
    exam = np.array([position[k] for k in exam_key])
    result, stripped = dict(key=old["val"], val_fold=[], hold=np.full(len(exam), np.nan, np.float32)), np.full(len(exam), np.nan, np.float32)
    checks = {k: np.full(len(exam), np.nan, np.float32) for k in ("moved", "field_stripped", "field_moved")}
    quiet = Referee().benign
    rows = np.random.default_rng(9).choice(quiet[val.counts[quiet] > 0], len(exam))
    blind = a.hide == 1
    for k in (None, 0, 1, 2):
        model = encoder(recipe).to(DEVICE).eval()
        tail = "" if k is None else f"_fold{k}"
        model.load_state_dict(load_file(runs / a.student / f"seed{a.seed}{tail}.safetensors"))
        vec, where = encode(model, tv, used)
        net = fit(train, vec, where, np.flatnonzero(fold != k) if k is not None else np.arange(len(fold)), a.seed, a.move, a.hide)
        vvec, vwhere = encode(model, vv, np.arange(len(e["views"])))
        scores = judge(net, val, vvec, vwhere, hide=blind)
        base = by_request(vvec[:, 0].float().cpu().numpy(), val.value, val.counts)
        reference = old["val"] if k is None else old["val_fold"][k]
        assert np.nanmax(np.abs(np.where(np.isfinite(base), base - reference, 0))) < 0.05
        if k is None:
            result["val"] = scores
            result["val_long"] = judge(net, val, vvec, vwhere, e["lengths"][: len(e["views"])] <= 512, blind)
        else:
            result["val_fold"].append(scores)
            pick = t["hold_fold"] == k
            result["hold"][pick] = judge(net, train, vec, where, hide=blind)[exam[pick]]
            stripped[pick] = judge(net, train, vec, where, attack_value, blind)[exam[pick]]
            checks["moved"][pick] = judge_moved(net, train, vec, where, exam[pick], val, vvec, vwhere, rows[pick], blind)
            field = vec[:, 0].float().cpu().numpy()[where[train.value]]
            owner = np.repeat(np.arange(len(train.counts)), train.counts)
            for name, use in (("field_stripped", ~train.mark), ("field_moved", train.mark)):
                top = np.full(len(train.counts), -np.inf, np.float32)
                np.maximum.at(top, owner[use], field[use])
                checks[name][pick] = top[exam[pick]]
            checks["field_moved"][pick] = np.maximum(checks["field_moved"][pick], base[rows[pick]])
    result["val_fold"] = np.stack(result["val_fold"])
    (runs / a.name).mkdir(exist_ok=True)
    np.savez(runs / a.name / f"seed{a.seed}.npz", recipe=json.dumps(recipe.dump() | {"request": a.benign, "move": a.move, "hide": a.hide}), data_id=data_id(), stripped=stripped, **checks, **result)
    referee = Referee()
    show(a.student, referee.report(old))
    show(a.name, referee.report(result))
    # The score that counts: held-out attacks judged inside benign requests, for both sides.
    moved, moved_old = dict(result, hold=checks["moved"]), dict(old, hold=checks["field_moved"])
    show(a.student + " moved", referee.report(moved_old))
    show(a.name + " moved", referee.report(moved))
    print("difference", referee.compare([moved], [moved_old]))
    for b in (0.001, 0.005):
        for who, run, sets in (("fields", old, ("hold", "field_stripped", "field_moved")), ("request", result, ("hold", "stripped", "moved"))):
            cuts = np.array([referee.cutoff(x[referee.benign], b, None) for x in run["val_fold"]])[t["hold_fold"]]
            share = [100 * ((run["hold"] if k == "hold" else stripped if k == "stripped" else checks[k]) > cuts).mean() for k in sets]
            print(f"{b} {who:8s} held-out attacks flagged {share[0]:.2f}%, without the attack values {share[1]:.2f}%, attack values in a benign request {share[2]:.2f}%")


if __name__ == "__main__":
    main()
