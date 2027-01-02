"""Re-export only records affected by the pilot's field-name cap, using the frozen gateway."""
import os
import json,sys,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
import pyarrow as pa
WORK = Path(os.environ.get("WAFI_WORK", "/data/wafi-work"))
P = WORK / "shellfull"
PREV = WORK / "shellpilot"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shell_request_pooling"))
from build_shell_dataset import FROZEN,RAW,iter_jsonl_zst,parse,verify,strip_anon_tokens


def restore(split):
    rows=pq.read_table(PREV/(split+".parquet"),columns=["uid","items"]).to_pylist()
    need={r["uid"]:r["items"] for r in rows if any(len(f["key"])==64 for f in r["items"])}
    fixed=[]
    with subprocess.Popen([FROZEN/"classifier_fields","--structured"],stdin=-1,stdout=-1) as p:
        for part in ("attacks_in_scope","benign_full","benign_hard"):
            if not need:break
            path=RAW/split/(part+".jsonl.zst")
            verify(path)
            for rec in iter_jsonl_zst(path):
                uid=rec["raw_sha256"]
                if uid not in need:continue
                pkt=dict(method=rec.get("method") or "GET",uri=rec.get("uri") or "/",headers=rec.get("headers") or [],
                         http_version=rec.get("http_version") or "HTTP/1.1",body=rec.get("body") or "",body_b64=rec.get("body_b64"))
                fresh=parse(p,json.dumps(pkt).encode("ascii")+b"\n")["fields"]
                for i,(old,new) in enumerate(zip(need.pop(uid),fresh,strict=True)):
                    full=strip_anon_tokens(new["name"].lower() if new["slot"]=="header" else new["name"]).encode()
                    assert old["key"]==full[-64:]
                    if len(full)>64:fixed.append(dict(uid=uid,index=i,key=full))
                if not need:break
    assert not need and not p.returncode
    pq.write_table(pa.Table.from_pylist(fixed),P/f"{split}_keys.parquet")
    print(split,len(fixed),len({f["uid"] for f in fixed}),flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:list(pool.map(restore,("train","val")))
