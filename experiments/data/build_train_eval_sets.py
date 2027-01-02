"""Turn exported fields into training rows, the validation exam and the source-holdout exam.

An attack value seen in validation never trains. A benign one trains only if at least `COMMON` training sites also
sent it: words such as `base64` or `localhost` are public vocabulary, not an answer leaked from one validation site.
An unlabelled field of an attack request never trains either:
nothing says whether it is harmless. Every field of a benign request is a benign example.
"""
import sys
from pathlib import Path
import glob
import json
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT, WORK, add_dataset_packages, sha

add_dataset_packages()
import numpy as np
import pyarrow.parquet as pq

from export_gateway_fields import digest

UNSEEN = ("internet_noise", "indonesia_web_logs", "http_tarpit")
LARGE = ("wamm", "openappsec_malicious")
ML = WORK / "v7/ml_v34"
COMMON = 3


def key(value):
    return digest(" ".join(value.decode("utf8", "replace").casefold().split()))


def load(split):
    with np.load(OUT / f"pool/{split}.npz") as f:
        pool = dict(f)
    ends = pool["lengths"].cumsum()
    buf = pool["data"].tobytes()
    pool["values"] = [buf[a:b] for a, b in zip(ends - pool["lengths"], ends)]
    pool["keys"] = np.array([key(v) for v in pool["values"]])
    pool["owner"] = np.repeat(np.arange(len(pool["uid"])), pool["counts"])
    return pool


def masks(split):
    out = {}
    for p in sorted(glob.glob(str(ML / f"{split}-*.parquet"))):
        for r in pq.read_table(p, columns=["source_raw_sha256", "label", "lang_mask", "is_augmented"]).to_pylist():
            if r["label"] and not r["is_augmented"]:
                out[r["source_raw_sha256"]] = out.get(r["source_raw_sha256"], 0) | r["lang_mask"]
    return out


def folds(sources, class_of):
    """Three groups of small sources. Greedy: each group gets a similar share of every attack class."""
    names = sorted(set(sources) - set(LARGE), key=lambda s: (-(sources == s).sum(), s))
    table = np.array([[(class_of[sources == s] >> c & 1).sum() for c in range(13)] for s in names], float)
    table /= table.sum(0).clip(1)
    load_, fold = np.zeros((3, 13)), {}
    for s, row in zip(names, table):
        room = [i for i in range(3) if list(fold.values()).count(i) < 6]
        best = min(room, key=lambda i: ((load_[i] + row) ** 2).sum() - (load_[i] ** 2).sum())
        fold[s] = best
        load_[best] += row
    return fold


def main():
    val, train = load("val"), load("train")
    fit = pq.read_table(WORK / "input512/fit.parquet").to_pylist()
    owners = pq.read_table(WORK / "v8local/train_records.parquet").to_pylist()
    old = {r["uid"]: r for r in pq.read_table(WORK / "input512/requests.parquet").to_pylist()}
    held = np.unique(val["keys"])
    index = {v: i for i, v in enumerate(train["values"][: len(train["views"])])}
    stats = Counter()

    benign_field = train["label"][train["owner"]] == 0
    freq = np.bincount(train["fields"][benign_field], minlength=len(index))
    first = np.full(len(index), -1)
    first[train["fields"][benign_field][::-1]] = train["owner"][benign_field][::-1]

    raw_keys = train["keys"][: len(index)]
    sites = np.unique(train["group"], return_inverse=True)[1]
    pair = np.unique(train["fields"][benign_field].astype(np.int64) * (sites.max() + 1) + sites[train["owner"]][benign_field])
    spread_of = np.bincount(pair // (sites.max() + 1), minlength=len(index))
    in_val = np.isin(raw_keys, held)
    shut = in_val & (spread_of < COMMON)
    used, rows = set(), []
    for r in fit:
        i = index.get(r["values"][0])
        if i is None or raw_keys[i] in used:
            stats["fit row not in pool"] += 1
            continue
        if in_val[i] if r["label"] else shut[i]:
            stats[f"fit row in validation, label {r['label']}"] += 1
            continue
        used.add(raw_keys[i])
        rows.append((i, r["label"], r["mask"], owners[r["owner"]]["source"], r["owner"], True))
    attack_keys = {raw_keys[i] for i, y, *_ in rows if y}
    fit_attacks = {key(r["values"][0]) for r in fit if r["label"]}
    source_of = train["source"]
    bad = shut | train["blocked"] | np.isin(raw_keys, list(fit_attacks | attack_keys))
    stats["benign values in all"] = int((freq > 0).sum())
    stats["common benign values shared with validation"] = int((in_val & ~shut & (freq > 0)).sum())
    stats["benign values dropped"] = int(((freq > 0) & bad).sum())
    for i in np.flatnonzero((freq > 0) & ~bad):
        if raw_keys[i] not in used:
            used.add(raw_keys[i])
            rows.append((i, 0, 0, source_of[first[i]], -1, False))
    value, label, mask, source, owner, base = map(np.array, zip(*rows))

    # Source holdout: attack requests that carry a labelled value, and share no group with attacks from other sources.
    position = {u: i for i, u in enumerate(train["uid"])}
    req = np.array([position[owners[o]["uid"]] if o >= 0 else -1 for o in owner])
    attacks = np.unique(req[label == 1])
    request_mask = np.zeros(len(train["uid"]), np.int64)
    np.bitwise_or.at(request_mask, req[label == 1], mask[label == 1])
    fold = folds(train["source"][attacks], request_mask[attacks])
    target_bytes = np.zeros(len(train["uid"]), np.int64)
    np.maximum.at(target_bytes, req[label == 1], train["lengths"][value[label == 1]])
    request_fold = np.array([fold.get(s, -1) for s in train["source"]])
    spread = {}
    for a in attacks:
        spread.setdefault(train["group"][a], set()).add(request_fold[a])
    exam = np.array([a for a in attacks if request_fold[a] >= 0 and len(spread[train["group"][a]]) == 1])

    def fields_of(pool, requests):
        starts = pool["counts"].cumsum() - pool["counts"]
        blocks = [np.unique(pool["fields"][starts[r] : starts[r] + pool["counts"][r]]) for r in requests]
        return np.concatenate(blocks), np.array([len(b) for b in blocks])

    hold_fields, hold_counts = fields_of(train, exam)
    lang = masks("val")
    attack = val["label"] == 1
    val_mask = np.array([lang.get(u, 0) if y else 0 for u, y in zip(val["uid"], attack)])
    assert (val_mask[attack] > 0).all()
    val_fields, val_counts = fields_of(val, range(len(val["uid"])))
    ok = ~(~attack & (val_counts == 0))
    if val["blocked"].any():
        wrong = np.zeros(len(attack), bool)
        wrong[val["owner"][val["blocked"][val["fields"]]]] = True
        ok &= ~(wrong & ~attack)
    groups = val["group"]
    half = np.array([digest(f"student-confirm:{g}") & 1 for g in groups])
    get = lambda name, fill: np.array([old[u][name] if u in old else fill for u in val["uid"]])
    longest = np.zeros(len(attack), np.int64)
    np.maximum.at(longest, val["owner"], val["lengths"][val["fields"]])
    np.savez(OUT / "exam.npz", data=val["data"], lengths=val["lengths"], views=val["views"], fields=val_fields,
             counts=val_counts, label=val["label"], mask=val_mask, source=val["source"], group=groups, ok=ok, confirm=half,
             novel=get("novel", False), old=np.array([u in old for u in val["uid"]]), target=get("raw_bytes", 0), longest=longest,
             calibration=get("calibration", False), hard=val["hard"], uid=val["uid"])
    np.savez(OUT / "train.npz", data=train["data"], lengths=train["lengths"], views=train["views"], value=value, label=label,
             mask=mask, source=source, base=base, freq=freq[value], fold=np.array([fold.get(s, -1) if y else -1 for s, y in zip(source, label)]),
             hold_fields=hold_fields, hold_counts=hold_counts, hold_mask=request_mask[exam], hold_source=train["source"][exam],
             hold_group=train["group"][exam], hold_fold=request_fold[exam], hold_target=target_bytes[exam])
    names = json.loads((ML / "manifest.json").read_text())["semantic_languages"]
    count = lambda m: {n: int((m >> i & 1).sum()) for i, n in enumerate(names)}
    sel = ok & (half == 0)
    doc = dict(dataset_snapshot_id="20261231_v3.4", classes=names, dropped=dict(stats), folds=fold,
               train=dict(attack=int(label.sum()), benign_base=int((base & (label == 0)).sum()), benign_all=int((label == 0).sum())),
               holdout=dict(requests=len(exam), classes=count(request_mask[exam]), long=int((target_bytes[exam] > 512).sum())),
               select=dict(attacks=int((attack & sel).sum()), benign=int((~attack & sel).sum()), classes=count(val_mask[sel]),
                           long=int((get("raw_bytes", 0)[sel] > 512).sum())),
               confirm=dict(attacks=int((attack & ok & (half == 1)).sum()), benign=int((~attack & ok & (half == 1)).sum()),
                            classes=count(val_mask[ok & (half == 1)])),
               sha256={f: sha(OUT / f) for f in ("exam.npz", "train.npz")})
    (OUT / "data.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
