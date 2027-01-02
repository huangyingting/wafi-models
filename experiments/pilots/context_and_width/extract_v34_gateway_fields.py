"""Rejoin approved v3.4 fields to gateway parses. No exams, no network, no new labels."""
import collections
import json
import os
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from wafi_datasets.core.http_wire import strip_anon_tokens
from wafi_datasets.core.io_zstd import iter_jsonl_zst
from wafi_datasets.pipeline.gateway_fields import GatewayFields

OUT = Path(os.environ.get("WAFI_WORK", "/data/wafi-work")) / "v8local"
ML = OUT.parent / "v7/ml_v34"
RAW = Path("artifacts/02_splits")
TOKEN = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]{0,30}|__proto__|constructor|prototype", re.I)
PART = re.compile(r"[^.\[\]]+")


def shape(v):
    t = v.strip()
    if not t:
        return "empty"
    if t in {"true", "false", "null"}:
        return t
    if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", t):
        return "number"
    if t.startswith(("/", "https://", "http://", "#/")):
        return "reference"
    if t[0] in "[{<":
        return "structured"
    return "text"


def context(slot, name, value, paired=None):
    # Only local structural features, never actual parameter names, site, route or neighbours.
    if slot == "uri_path":
        return "path"
    if slot == "raw_body":
        return "document"
    if name.startswith("filename:"):
        return "file"
    if slot == "header":
        return "header"
    is_name = name.startswith("name:")
    key = name.removeprefix("name:")
    base = "json" if key.startswith("json.") else "xml" if key.startswith("xml.") else "arg"
    parts = PART.findall(key[:128])
    if base in ("json", "xml"):
        parts = parts[1:]
    path = ".".join(p.lower() if TOKEN.fullmatch(p) else "i" if p.isdecimal() else "k" for p in parts[-4:])
    if is_name:
        return f"{base} {path} name {shape(paired) if paired is not None else 'unknown'}"
    return f"{base} {path} value {shape(value)}"


def fields(gw, rec):
    parsed = gw(rec)
    out = []
    for i, (slot, key, value) in enumerate(parsed):
        other = None
        if key.startswith("name:") and i + 1 < len(parsed):
            s, n, v = parsed[i + 1]
            if s == slot and n == value[:64]:
                other = v
        name = strip_anon_tokens(key)
        text = strip_anon_tokens(value)
        out.append((slot, name, text, context(slot, name, text, other)))
    return out


def run(split):
    assert split in ("train", "val")
    meta = json.loads((ML / "manifest.json").read_text())
    assert meta["fields"] == "gateway" and meta["shortcut_audit_passed"]
    wanted = collections.defaultdict(list)
    cols = ["record_id", "value", "label", "surface", "param_key", "source_raw_sha256",
            "source", "split_group", "is_augmented", "is_hard_benign", "langs", "lang_mask", "train_similarity"]
    for p in sorted(ML.glob(split + "-*.parquet")):
        for r in pq.read_table(p, columns=cols).to_pylist():
            if r["is_augmented"] or r["source"] in ("format_twin", "clean_address"):
                continue
            wanted[r["record_id"], r["source_raw_sha256"]].append(r)
    print(split, len(wanted), "original requests to match", flush=True)
    counts = collections.Counter()
    examples, full, records, users = [], [], [], []
    unique = {}
    with GatewayFields(Path(os.environ["WAFI_FIELDS_BIN"])) as gw:
        for label, file in [(1, "attacks_in_scope"), (0, "benign_full"), (0, "benign_hard")]:
            for rec in iter_jsonl_zst(RAW / split / (file + ".jsonl.zst")):
                key = rec["id"], rec["raw_sha256"]
                if key not in wanted:
                    continue
                targets = wanted.pop(key)
                assert all(r["label"] == label for r in targets)
                parsed = fields(gw, rec)
                index = {(s, k, v): c for s, k, v, c in parsed}
                owner = len(records)
                r0 = targets[0]
                records.append(dict(owner=owner, uid=key[1], label=label, group=r0["split_group"], source=r0["source"]))
                for r in targets:
                    slot, name, value = r["surface"], r["param_key"], r["value"]
                    c = index.get((slot, name, value))
                    if c is None:
                        counts[f"absent_{label}_{slot}"] += 1
                        continue
                    examples.append(dict(owner=owner, label=label, slot=slot, text=value, context=c,
                                         mask=int(r["lang_mask"]), langs=r["langs"], hard=r["is_hard_benign"],
                                         sim=r["train_similarity"], name=name.startswith("name:")))
                    counts[f"matched_{label}"] += 1
                if split == "val":
                    ids = set()
                    for slot, _, value, c in parsed:
                        if len(value) < 4:
                            continue
                        if len(value) > 16384:
                            counts["head_tail"] += 1
                            value = value[:12288] + value[-4096:]
                        token = (slot, value, c)
                        if token not in unique:
                            unique[token] = len(full)
                            full.append(dict(slot=slot, text=value, context=c))
                        ids.add(unique[token])
                    users.append(dict(owner=owner, fields=sorted(ids)))
            print(split, file, len(records), "requests", len(examples), "labels", len(full), "distinct fields", flush=True)
    counts["unmatched_records"] = len(wanted)
    assert len(wanted) < len(records) * .01, counts
    assert len({r["uid"] for r in records}) == len(records)
    for name, rows in (("examples", examples), ("records", records), ("all", full), ("owners", users)):
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), OUT / f"{split}_{name}.parquet", compression="zstd")
    print(split, dict(counts), flush=True)
    (OUT / (split + "_audit.json")).write_text(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    run(sys.argv[1])
