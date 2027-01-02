"""Rejoin the frozen natural training pool and whole validation requests via WaFi."""
import os
import base64
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from wafi_datasets.core.http_wire import strip_anon_tokens
from wafi_datasets.core.io_zstd import iter_jsonl_zst

OUT = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "input512"
OLD = OUT.parent / "v8local"
ML = OUT.parent / "v7/ml_v34"
RAW = Path(os.environ.get("WAFI_DATASETS", "/data/wafi-datasets")) / "artifacts/02_splits"
LOCK = json.loads((OLD / "provenance.json").read_text())


def verify(path, table="input_sha256", key=None):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == LOCK[table][key or str(path.relative_to(path.parent.parent))]


def clean(data):
    return strip_anon_tokens(data.decode("utf8", "surrogateescape")).encode("utf8", "surrogateescape")


def convert(f):
    raw = clean(base64.b64decode(f["bytes_b64"], validate=True))
    slot = f["slot"]
    name = f["name"].lower() if slot == "header" else f["name"]
    key = slot, strip_anon_tokens(name[:64]), strip_anon_tokens(raw.decode("utf8", "replace"))
    values = {raw: "raw"}
    for path, data in f["views"]:
        values.setdefault(clean(base64.b64decode(data, validate=True)), "+".join(path).lower())
    repeat = ""
    if f["repeated"]:
        i, n = f["repeated"]
        repeat = "first" if not i else "last" if i == n-1 else "middle"
    meta = (f["source"], f["role"], f["kind"], f["path"], repeat, "ref" if f["xml_reference"] else "")
    return key, (tuple(values), tuple(values.values()), meta)


def row(item):
    values, paths, meta = item
    return dict(values=list(values), paths=list(paths), meta=list(meta))


def parse(proc, packet):
    proc.stdin.write(packet)
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def run(split):
    assert split in ("train", "val")
    verify(ML / "manifest.json")
    verify(OUT / "classifier_fields_v1", key="examples/classifier_fields")
    old = OLD / ("requests.parquet" if split == "val" else "train_records.parquet")
    verify(old, "stage_sha256", old.name)
    requests = pq.read_table(old).to_pylist()
    wanted = defaultdict(list)
    cols = ["record_id", "source_raw_sha256", "surface", "param_key", "value", "label", "lang_mask",
            "is_augmented", "source", "split_group"]
    for p in sorted(ML.glob(f"{split}-*.parquet")):
        verify(p)
        for r in pq.read_table(p, columns=cols).to_pylist():
            if not r["is_augmented"] and r["source"] not in ("format_twin", "clean_address"):
                wanted[r["record_id"], r["source_raw_sha256"]].append(r)
    assert len(wanted) == len(requests)
    counts = Counter()
    examples, unique, owners = [], {}, []
    with subprocess.Popen([OUT / "classifier_fields", "--structured"], stdin=-1, stdout=-1) as cur, \
         subprocess.Popen([OUT / "classifier_fields_v1"], stdin=-1, stdout=-1) as prev:
        for label, file in [(1, "attacks_in_scope"), (0, "benign_full"), (0, "benign_hard")]:
            p = RAW / split / (file + ".jsonl.zst")
            verify(p)
            for rec in iter_jsonl_zst(p):
                key = rec["id"], rec["raw_sha256"]
                targets = wanted.pop(key, None)
                if not targets:
                    continue
                owner = len(owners)
                prior = requests[owner]
                assert prior["uid"] == key[1] and prior["owner"] == owner and prior["label"] == label
                packet = json.dumps(dict(method=rec.get("method") or "GET", uri=rec.get("uri") or "/",
                    headers=rec.get("headers") or [], http_version=rec.get("http_version") or "HTTP/1.1",
                    body=rec.get("body") or "", body_b64=rec.get("body_b64"))).encode("ascii") + b"\n"
                parsed = parse(cur, packet)
                assert parsed["version"] == 2
                old_fields = parse(prev, packet)
                assert old_fields == [[f["slot"], f["name"], base64.b64decode(f["bytes_b64"]).decode("utf8", "replace")]
                                      for f in parsed["fields"] if f["bytes_b64"]], owner
                counts["incomplete"] += int(parsed["incomplete"])
                lookup = defaultdict(set)
                field_ids, target_ids = [], []
                for f in parsed["fields"]:
                    counts["views_limited"] += int(f["views_limited"])
                    counts["fields"] += 1
                    k, item = convert(f)
                    lookup[k].add(item)
                    if split == "val" and len(k[-1]) >= 4:
                        field_ids.append(unique.setdefault(item, len(unique)))
                for r in targets:
                    assert r["label"] == label and r["split_group"] == prior["group"]
                    matches = lookup[r["surface"], r["param_key"], r["value"]]
                    if len(matches) != 1:
                        counts["ambiguous" if matches else f"absent_{label}"] += 1
                        continue
                    counts[f"matched_{label}"] += 1
                    item, = matches
                    if split == "train":
                        examples.append(dict(**row(item), owner=owner, label=label, mask=int(r["lang_mask"])))
                    elif len(r["value"]) >= 4:
                        target_ids.append(unique[item])
                owners.append(dict(fields=field_ids, targets=target_ids, incomplete=parsed["incomplete"]))
            print(split, file, len(owners), dict(counts), flush=True)
    assert not wanted and not cur.returncode and not prev.returncode
    if split == "val":
        examples = [row(k) for k in unique]
        pq.write_table(pa.Table.from_pylist(owners), OUT / "owners.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(examples), OUT / (split + ".parquet"), compression="zstd")
    counts.update(requests=len(owners), rows=len(examples))
    (OUT / (split + ".json")).write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    run(sys.argv[1])
