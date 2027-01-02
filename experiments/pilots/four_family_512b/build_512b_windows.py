"""Window once before tokenization. Keep request identity and calibration out of all features."""
import os
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import unquote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "input512"
OLD = OUT.parent / "v8local"
SEEDS = (1, 2, 3)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name, folder=OUT):
    return pq.read_table(folder / (name + ".parquet")).to_pylist()


def write(name, items):
    pq.write_table(pa.Table.from_pylist(items), OUT / (name + ".parquet"), compression="zstd")


def key(v):
    return " ".join(v.decode("utf8", "replace").casefold().split())


def keys(r):
    return {key(v) for v in r["values"]} - {""}


def eligible(r):
    return len(unquote(r["values"][0].decode("utf8", "replace"))) >= 4


def local_views(r):
    # Document-to-text reductions concatenate unrelated scalars, breaking field attribution.
    pairs = [(v, p) for v, p in zip(r["values"], r["paths"], strict=True)
             if not {"json", "xml"}.intersection(p.split("+"))]
    r["values"], r["paths"] = map(list, zip(*pairs))
    return r


def hint(r, path, mode):
    if mode == "raw":
        return ""
    source, role, kind, shape, repeat, ref = r["meta"]
    if mode == "decode":
        return path
    if mode == "type":
        return f"{path} {source} {role} {kind}"
    assert mode == "local"
    return " ".join(filter(None, [path, role, kind, shape, repeat, ref]))


def windows(r, mode="local"):
    for v, path in zip(r["values"], r["paths"], strict=True):
        desc = hint(r, path, mode)
        for start in range(0, max(len(v)-512, 0), 256):
            yield desc, v[start:start+512]
        yield desc, v[-512:]
        if mode == "raw":
            break


def metadata_audit(tr, val, requests, full):
    """Training-only smoothed lookup. Evaluate direct labels, never a request max over missing fields."""
    def features(r):
        return tuple(r["meta"]) if full else tuple(hint(r, p, "local") for p in r["paths"])
    def score(r):
        p, n = stats[features(r)]
        return (p + 1.) / (p+n+2)
    stats = defaultdict(lambda: [0, 0])
    for r in tr:
        stats[features(r)][1-r["label"]] += 1
    groups = [[], []]
    for r in requests:
        if not r["calibration"]:
            groups[r["label"]].extend(score(val[j]) for j in r["targets"])
    neg, pos = (np.sort(x) for x in groups)
    area = sum(np.searchsorted(neg, pos, side=s).mean() for s in ("left", "right")) / (2*len(neg))
    return dict(auc=round(float(area), 5), natural_negative=len(neg), positive=len(pos))


def prepare():
    ref = json.loads((OLD / "provenance.json").read_text())
    tr = read("train_records", OLD)
    requests = read("requests", OLD)
    for k in ("uid", "group"):
        assert not {r[k] for r in tr} & {r[k] for r in requests}
    assert not {r["group"] for r in requests if r["calibration"]} & {r["group"] for r in requests if not r["calibration"]}
    val = [local_views(r) for r in read("val")]
    owners = read("owners")
    for r, fields in zip(requests, owners, strict=True):
        r.update(fields)
        assert set(r["targets"]) <= set(r["fields"])
        r["raw_bytes"] = max((len(val[i]["values"][0]) for i in r["targets"]), default=0)
    held = {v for r in val for v in keys(r)}
    train = read("train")
    random.Random(317).shuffle(train)
    chosen, seen, skipped = [], set(), Counter()
    for r in train:
        local_views(r)
        if not eligible(r):
            skipped["short"] += 1
            continue
        fingerprint = key(r["values"][0])
        if not fingerprint or held.intersection(keys(r)):
            skipped["empty_or_overlap"] += 1
            continue
        if fingerprint in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(fingerprint)
        chosen.append(r)
    assert not held & {v for r in chosen for v in keys(r)}
    assert not {"internet_noise", "indonesia_web_logs", "http_tarpit"} & {tr[r["owner"]]["source"] for r in chosen}
    write("fit", chosen)
    write("score", val)
    write("requests", requests)
    stats = dict(dataset_snapshot_id=ref["dataset_snapshot_id"], source=ref["sources"], width=512, stride=256,
        seeds=SEEDS, skipped=skipped, train=len(chosen), positives=sum(r["label"] for r in chosen),
        val=len(val), eligible_val=sum(map(eligible, val)), evaluation=Counter(
        "calibration" if r["calibration"] else "attacks" if r["label"] else "benign" for r in requests),
        target_missing=sum(r["label"] and not r["targets"] for r in requests),
        structure_with_source=metadata_audit(chosen, val, requests, True),
        model_metadata_only=metadata_audit(chosen, val, requests, False),
        raw_lengths={str(n):sum(r["label"] and r["raw_bytes"]>n for r in requests) for n in (512,1024)},
        input_sha256={k:sha(OUT/k) for k in ("classifier_fields","classifier_fields_v1","train.parquet","val.parquet",
                      "fit.parquet","score.parquet","requests.parquet","owners.parquet","export.py","data.py")})
    assert stats["evaluation"] == {"calibration":7083,"attacks":21066,"benign":13251}
    (OUT / "design.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    prepare()
