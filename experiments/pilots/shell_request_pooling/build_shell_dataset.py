"""Local held-out, request-supervised Shell pilot. Never use exams or run any input."""
import os
import base64
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import pyarrow as pa
import pyarrow.parquet as pq

WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
ROOT = WORK / "shellpilot"
FROZEN = WORK / "input512"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "four_family_512b"))
from export_512b_pool import ML, RAW, OLD, verify, clean, iter_jsonl_zst, parse, strip_anon_tokens


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def annotations(split):
    labels = defaultdict(list)
    keys = ["record_id","source_raw_sha256","lang_mask","is_augmented","label","surface",
            "param_key","value","payload_skeleton","source","split_group","is_hard_benign","train_similarity"]
    for path in sorted(ML.glob(split+"-*.parquet")):
        verify(path)
        for r in pq.read_table(path,columns=keys).to_pylist():
            if not r["is_augmented"] and r["source"] not in ("format_twin","clean_address"):
                labels[r["source_raw_sha256"]].append(r)
    return {k:rs for k,rs in labels.items() if not rs[0]["label"] or all(t["lang_mask"]==16 for t in rs)}


def sample():
    lock = json.loads((FROZEN/"design.json").read_text())
    for k in ("classifier_fields","requests.parquet","fit.parquet"):
        assert sha(FROZEN/k)==lock["input_sha256"][k]
    verify(ML/"manifest.json")
    assert json.loads((ML/"manifest.json").read_text())["semantic_languages"][4]=="shell"
    val = annotations("val")
    train = annotations("train")
    raw = pq.read_table(OLD/"train_records.parquet", columns=["uid"]).column(0).to_pylist()
    eligible = {raw[r["owner"]] for r in pq.read_table(FROZEN/"fit.parquet",columns=["owner","mask","label"]).to_pylist()
                if not r["label"] or r["mask"]==16}
    assert not set(train)&set(val)
    assert not {v[0]["split_group"] for v in train.values()}&{v[0]["split_group"] for v in val.values()}
    held = {r["payload_skeleton"] for rs in val.values() for r in rs if r["label"]}
    cal = {r["uid"]:r["calibration"] for r in pq.read_table(FROZEN/"requests.parquet",
           columns=["uid","calibration"]).to_pylist()}
    pos = [k for k,rs in train.items() if rs[0]["label"] and k in eligible
           and not any(r["payload_skeleton"] in held for r in rs)]
    assert not {r["source"] for k in pos for r in train[k]}&{"http_tarpit","indonesia_web_logs","internet_noise"}
    neg = [k for k,rs in train.items() if not rs[0]["label"] and k in eligible]
    rng = random.Random(957)
    rng.shuffle(neg)
    tech = {"source_code","tldr_pages","github_docs","ghsa_advisories"}
    special = [k for k in neg if train[k][0]["source"] in tech][:3000]
    chosen = set(special)
    pool = [k for k in neg if k not in chosen][:9000]
    tr = {k:train[k] for k in pos+special+pool}
    for split,table in (("train",tr),("val",val)):
        small = {}
        for uid,rs in table.items():
            r = rs[0]
            small[uid]=dict(id=r["record_id"],label=r["label"],group=hashlib.sha256(r["split_group"].encode()).hexdigest(),
                source=r["source"],hard=any(x["is_hard_benign"] for x in rs),cal=bool(split=="val" and cal[uid]),
                novel=all(x["train_similarity"] is not None and x["train_similarity"]<.5 for x in rs),
                targets={(x["surface"],x["param_key"],x["value"]) for x in rs} if r["label"] else set())
        print(split,len(small),sum(x["label"] for x in small.values()),flush=True)
        yield split,small


def extract(job):
    split, wanted = job
    out = []
    with subprocess.Popen([FROZEN/"classifier_fields","--structured"],stdin=-1,stdout=-1) as proc:
        for fname in ("attacks_in_scope","benign_full","benign_hard"):
            if not wanted:
                break
            path = RAW/split/(fname+".jsonl.zst")
            verify(path)
            for rec in iter_jsonl_zst(path):
                uid = rec["raw_sha256"]
                if uid not in wanted or rec["id"]!=wanted[uid]["id"]:
                    continue
                data = wanted.pop(uid)
                data.pop("id")
                target = data.pop("targets")
                packet = dict(method=rec.get("method") or "GET",uri=rec.get("uri") or "/",
                    headers=rec.get("headers") or [],http_version=rec.get("http_version") or "HTTP/1.1",
                    body=rec.get("body") or "",body_b64=rec.get("body_b64"))
                result = parse(proc,json.dumps(packet).encode("ascii")+b"\n")
                assert result["version"]==2
                items = []
                for f in result["fields"]:
                    name = f["name"].lower() if f["slot"]=="header" else f["name"]
                    v = clean(base64.b64decode(f["bytes_b64"],validate=True))
                    match = (f["slot"],strip_anon_tokens(name[:64]),v.decode("utf8","replace")) in target
                    order = ""
                    if f["repeated"]:
                        i,n=f["repeated"]
                        order="first" if i==0 else "last" if i==n-1 else "middle"
                    context = [packet["method"],f["source"],f["role"],f["kind"],f["path"],order]
                    key = strip_anon_tokens(name).encode("utf8")[-64:]
                    items.append(dict(v=v,key=key,context=context,marked=match))
                assert items
                out.append(dict(**data,uid=uid,items=items,incomplete=result["incomplete"]))
                if not wanted:
                    break
            print(split,fname,len(out),len(wanted),flush=True)
    assert not wanted and not proc.returncode
    pq.write_table(pa.Table.from_pylist(out),ROOT/(split+".parquet"),compression="zstd")
    return len(out)


if __name__=="__main__":
    jobs=list(sample())
    with ProcessPoolExecutor(2) as p:
        print(list(p.map(extract,jobs)))
