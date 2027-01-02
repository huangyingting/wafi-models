"""Split whole requests into the fields WaFi inspects. Writes one deduplicated value table and a field list per request.

Every benign request is exported, but only the attacks that the dataset selected: the others failed its label checks.
"""
import base64
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path
from hashlib import sha256
from itertools import islice
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATASETS, OUT, SPLITS, WORK, add_dataset_packages

add_dataset_packages()
import numpy as np
import pyarrow.parquet as pq
from wafi_datasets.core.http_wire import strip_anon_tokens
from wafi_datasets.core.taxonomy import value_skeleton
from wafi_datasets.core.registry import load_registry
from wafi_datasets.pipeline.benchmark import collect_external_fingerprints

BINARY = WORK / "input512/classifier_fields"
CHUNK = 1000


def clean(data):
    return strip_anon_tokens(data.decode("utf8", "surrogateescape")).encode("utf8", "surrogateescape")


def digest(text):
    return int.from_bytes(sha256(text.encode("utf8", "replace")).digest()[:8], "little", signed=True)


def start(selected, fingerprints, wrong):
    global proc, keep, external, mislabelled
    keep, external, mislabelled = selected, fingerprints, wrong
    proc = subprocess.Popen([BINARY, "--structured"], stdin=-1, stdout=-1)


def work(job):
    label, lines = job
    table, rows = {}, []
    for line in lines:
        rec = json.loads(line)
        uid = rec["raw_sha256"]
        if rec.get("is_large_binary") or (label and uid not in keep):
            continue
        if external and (uid in external.raw_hashes or str(rec.get("payload_skeleton") or "") in external.payload_skeletons):
            continue
        packet = dict(method=rec.get("method") or "GET", uri=rec.get("uri") or "/", headers=rec.get("headers") or [],
                      http_version=rec.get("http_version") or "HTTP/1.1", body=rec.get("body") or "",
                      body_b64=rec.get("body_b64"))
        proc.stdin.write(json.dumps(packet).encode("ascii") + b"\n")
        proc.stdin.flush()
        fields = []
        for f in json.loads(proc.stdout.readline())["fields"]:
            raw = clean(base64.b64decode(f["bytes_b64"]))
            if len(unquote(raw.decode("utf8", "replace"))) < 4:
                continue
            if raw not in table:
                views = {clean(base64.b64decode(data)) for path, data in f["views"]
                         if not {"json", "xml"}.intersection(p.lower() for p in path)}
                text = raw.decode("utf8", "replace")
                blocked = (external is not None and value_skeleton(text) in external.value_skeletons
                           or sha256(text.encode()).hexdigest() in mislabelled)
                table[raw] = len(table), tuple(sorted(views - {raw})), blocked
            fields.append((table[raw][0], f["slot"], strip_anon_tokens(f["name"][:64])))
        rows.append((uid, label, rec["source"], digest(str(rec.get("split_group") or rec["group_id"])),
                     bool(rec.get("is_hard_benign")), fields))
    return [(k, *v[1:]) for k, v in table.items()], rows


def jobs(split):
    for label, name in ((1, "attacks_in_scope"), (0, "benign_full")):
        with subprocess.Popen(["zstd", "-dc", SPLITS / split / f"{name}.jsonl.zst"], stdout=-1) as p:
            while block := list(islice(p.stdout, CHUNK)):
                yield label, block


def main(split):
    old = WORK / ("v8local/train_records.parquet" if split == "train" else "input512/requests.parquet")
    wanted = {r["uid"] for r in pq.read_table(old, columns=["uid", "label"]).to_pylist() if r["label"]}
    # The external suites must stay unseen, so their values never enter training.
    external = None
    if split == "train":
        external = collect_external_fingerprints(load_registry(DATASETS))
        print("external fingerprints", external.counts_by_source, flush=True)
    lines = (DATASETS / "registry/reviewed_labels.tsv").read_text("utf8").splitlines()[1:]
    wrong = {line.split("\t")[0] for line in lines if line.split("\t")[2] == "benign"}
    table, views, blocked, names, seen = {}, [], [], {}, set()
    meta, counts, ids, slots, keys = [], [], [], [], []
    with mp.Pool(34, start, (wanted, external, wrong)) as pool:
        for values, rows in pool.imap(work, jobs(split)):
            remap = []
            for value, extra, bad in values:
                i = table.setdefault(value, len(table))
                if i == len(views):
                    views.append(extra)
                    blocked.append(bad)
                remap.append(i)
            for uid, label, source, group, hard, fields in rows:
                if uid in seen:
                    continue
                seen.add(uid)
                meta.append((uid, label, source, group, hard))
                counts.append(len(fields))
                for v, slot, name in fields:
                    ids.append(remap[v])
                    slots.append(names.setdefault(slot, len(names)))
                    keys.append(names.setdefault(name, len(names)))
            if len(meta) % 50000 < CHUNK:
                print(split, len(meta), "requests", len(ids), "fields", len(table), "values", flush=True)
    print("selected attacks not exported", len(wanted - seen))
    values = list(table)
    own = [len(v) for v in views]
    for extra in views:
        values.extend(extra)
    uid, label, source, group, hard = map(np.array, zip(*meta))
    np.savez(OUT / f"pool/{split}.npz", data=np.frombuffer(b"".join(values), np.uint8),
             lengths=np.array([len(v) for v in values]), views=np.array(own), blocked=np.array(blocked), uid=uid, label=label.astype(np.int8),
             source=source, group=group, hard=hard, counts=np.array(counts), fields=np.array(ids, np.int32),
             slots=np.array(slots, np.int32), names=np.array(keys, np.int32), strings=np.array(list(names)))
    print("done", split, len(meta), "requests", len(ids), "fields", len(own), "values", sum(own), "views",
          sum(map(len, values)) / 1e6, "MB")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("val", "train"):
        main(name)
