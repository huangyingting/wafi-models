"""Freeze a matched train sample; split validation by group and keep entire requests intact."""
import os
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
import re
import urllib.parse
import pyarrow as pa
import pyarrow.parquet as pq
from wafi_models.common.normalize import extract_decoded_views, split_model_prefix

W = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v8local"
LANG = json.loads((W.parent / "v7/ml_v34/manifest.json").read_text())["semantic_languages"]


def read(name):
    return pq.read_table(W / (name + ".parquet")).to_pylist()


def save(name, rows):
    pq.write_table(pa.Table.from_pylist(rows), W / (name + ".parquet"), compression="zstd")


def key(v):
    x = v
    for _ in range(3):
        x = urllib.parse.unquote_plus(x)
    return " ".join(x.casefold().split())


def views(row):
    prefix = f"[SLOT:{row['slot'].upper()}] [METHOD:POST] "
    return list(dict.fromkeys(re.sub(r"[ \n\r\t\f\v]+", " ", split_model_prefix(s)[1])
                              for s in extract_decoded_views(prefix + row["text"])))


def usable(row):
    return len(urllib.parse.unquote_plus(row["text"])) >= 4


def outline(text):
    # Preserve order of delimiters and run types, not identifier spelling, domains or paths.
    return re.sub(r"[^\W\d_]+|[0-9]+|\s+", lambda m: "w" if m[0][0].isalpha() else
                  "n" if m[0][0].isdigit() else " ", text[:256])[:48]


def local(row, text):
    return row["context"] + " | " + outline(text)


def anchors(text):
    return set(re.findall(r"[a-z]{3,20}|[<>{}\[\]$()\\/;:|=]{2,6}", text.lower()[:1024]))


def features(r):
    vs = views(r)
    return dict(views=vs, context=r["context"], length=len(vs[0].encode()), slot=r["slot"])


def primary(r):
    return r["langs"][0] if len(r["langs"]) == 1 else "multi"


def prepare():
    rng = random.Random(317)
    tr, va = read("train_records"), read("val_records")
    for column in ("uid", "group"):
        assert not {x[column] for x in tr} & {x[column] for x in va}
    val = read("val_all")
    valkeys = {key(v) for x in val for v in [x["text"], *views(x)]}
    train = read("train_examples")
    rng.shuffle(train)
    positive, negative = defaultdict(list), defaultdict(list)
    skipped = Counter()
    fingerprints = set()
    for r in train:
        if not usable(r):
            skipped["short"] += 1
            continue
        vs = views(r)
        keys = {key(v) for v in [r["text"], *vs]} - {""}
        if not keys or keys & valkeys:
            skipped["normalised_overlap_or_empty"] += 1
            continue
        ident = key(vs[0])
        if ident in fingerprints:
            skipped["duplicate"] += 1
            continue
        fingerprints.add(ident)
        r["family"] = primary(r)
        r["main"] = vs[0]
        r["bucket"] = r["context"].split()[0]
        (positive[r["family"]] if r["label"] else negative[r["bucket"]]).append(r)
    # Cap repeated structures independently of the site that supplied them.
    chosen, counts = [], Counter()
    for family, values in sorted(positive.items()):
        n = 0
        for r in values:
            txt = r["main"].lower()
            start = re.search(r"[|;&`'\"<>$(){}\\]|\.\./", txt)
            stem = txt[start.start() if start else 0:][:180]
            pattern = re.sub(r"\d+|\b(?=\w*\d)\w{8,}", "0", stem)
            pattern = re.sub(r"(?:\bnull\s*,\s*)+null\b", "null", pattern)
            if counts[family, pattern] >= 8:
                continue
            counts[family, pattern] += 1
            chosen.append(r)
            n += 1
            if n == 3500:
                break
    rng.shuffle(chosen)
    result, pair_counts = [], Counter()
    for bucket, pool in sorted(negative.items()):
        pool.sort(key=lambda x: x["hard"])
        inv = defaultdict(list)
        for i, r in enumerate(pool):
            for k in sorted(anchors(r["main"])):
                inv[k].append(i)
        taken = set()
        available = list(range(len(pool)))
        rng.shuffle(available)
        def next_control():
            while available and available[-1] in taken:
                available.pop()
            return available.pop()
        for pos in (r for r in chosen if r["bucket"] == bucket):
            if len(taken) + 2 > len(pool):
                break
            matched = None
            for k in sorted(anchors(pos["main"]), key=lambda a: (len(inv[a]), a)):
                ids = inv[k]
                while ids and ids[-1] in taken:
                    ids.pop()
                if ids:
                    matched = ids.pop()
                    break
            if matched is None:
                # Draw a distinct example in this same structural class.
                matched = next_control()
            else:
                pair_counts[pos["family"]] += 1
            taken.add(matched)
            control = next_control()
            taken.add(control)
            for r in (pos, pool[matched], pool[control]):
                result.append(dict(**features(r), label=r["label"], mask=r["mask"], owner=r["owner"],
                                   family=r["family"], pair=len(result)//3))
    assert all(len({r["context"].split()[0] for r in chunk}) == 1 and [r["label"] for r in chunk] == [1,0,0]
               for chunk in (result[i:i+3] for i in range(0,len(result),3)))
    assert not {key(v) for r in result for v in r["views"] if key(v)} & valkeys
    assert set(LANG) <= {r["family"] for r in result}
    save("fit", result)
    rows = [dict(**features(r), active=usable(r)) for r in val]
    save("score", rows)
    byid = {(x["slot"], x["text"], x["context"]): i for i, x in enumerate(val)}
    gold = defaultdict(list)
    for r in read("val_examples"):
        gold[r["owner"]].append(r)
    meta = []
    attack_groups = {r["group"] for r in va if r["label"]}
    for rec, ids in zip(va, read("val_owners"), strict=True):
        assert rec["owner"] == ids["owner"]
        group = rec["group"]
        calibration = group not in attack_groups and int(hashlib.sha256(("cal:" + group).encode()).hexdigest()[:8], 16) % 3 == 0
        labels = gold[rec["owner"]]
        family = {primary(x) for x in labels}
        target = [byid[x["slot"], x["text"], x["context"]] for x in labels if len(x["text"]) >= 4]
        assert set(target) <= set(ids["fields"])
        meta.append(dict(**rec, fields=ids["fields"], calibration=calibration, targets=target,
                         family=next(iter(family)) if len(family) == 1 else "multi",
                         length=max((rows[i]["length"] for i in target), default=0),
                         hard=any(x["hard"] for x in labels),
                         novel=bool(labels) and all(x["sim"] is not None and x["sim"] < .5 for x in labels)))
    assert not {r["group"] for r in meta if r["calibration"]} & {r["group"] for r in meta if not r["calibration"]}
    save("requests", meta)
    report = dict(train=len(result), attack_counts=dict(Counter(r["family"] for r in result if r["label"])),
                  shared_anchors=dict(pair_counts), filtered=dict(skipped), validation=len(meta),
                  cal=sum(r["calibration"] for r in meta), val_attacks=sum(r["label"] for r in meta),
                  distinct_fields=len(rows), skipped_fields=sum(not r["active"] for r in rows),
                  long_targets=sum(r["label"] and r["length"] > 128 for r in meta))
    print(json.dumps(report))
    (W / "design.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    prepare()
