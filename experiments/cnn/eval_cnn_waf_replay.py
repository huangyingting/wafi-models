"""Send every validation request through the gateway and store which ones the WAF blocks.

    eval_cnn_waf_replay.py GATEWAY_BINARY [wafi-semantic] [wafi-crs+semantic]

Writes `waf_<profile>.npz` with one status per request, in the order of the Student path's `exam.npz`.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from paths import DATASETS, OUT, SPLITS, WORK, add_dataset_packages

add_dataset_packages()
import numpy as np
from wafi_datasets.core.http_wire import record_to_raw_http
from wafi_datasets.pipeline.benchmark import PROTOCOL_REJECT_STATUSES, WAF_BLOCK_STATUSES
from wafi_datasets.pipeline.replay import DummyBackendServer, send_raw_http

HERE = WORK / "cnn"
SCRIPT = DATASETS / "benchmarks/engines/wafi_waf.sh"


def packets():
    for name in ("attacks_in_scope", "benign_full"):
        with subprocess.Popen(["zstd", "-dc", SPLITS / "val" / f"{name}.jsonl.zst"], stdout=-1) as p:
            for line in p.stdout:
                rec = json.loads(line)
                yield rec["raw_sha256"], record_to_raw_http(rec)


def main(binary, profiles):
    with np.load(OUT / "exam.npz") as f:
        uid, label = f["uid"], f["label"]
    place = {u: i for i, u in enumerate(uid)}
    for profile in profiles:
        folder = HERE / f"gateway-{profile}"
        env = dict(os.environ, WAFI_GATEWAY_BIN=binary)
        run = lambda action: subprocess.run(["bash", SCRIPT, action, profile, folder], env=env, check=True)
        status = np.zeros(len(uid), np.int16)
        send = lambda item: (place[item[0]], send_raw_http(item[1], "127.0.0.1", 18081, rewrite_host="bench.test")[0])
        with DummyBackendServer(port=18080):
            run("start")
            try:
                todo = (p for p in packets() if p[0] in place)
                with ThreadPoolExecutor(24) as pool:
                    while block := list(islice(todo, 4000)):
                        for i, code in pool.map(send, block):
                            status[i] = code
            finally:
                run("stop")
        blocked, refused = np.isin(status, list(WAF_BLOCK_STATUSES)), np.isin(status, list(PROTOCOL_REJECT_STATUSES))
        np.savez(HERE / f"waf_{profile}.npz", uid=uid, status=status, blocked=blocked, refused=refused)
        for y, name in enumerate(("benign", "attack")):
            m = label == y
            print(f"{profile} {name}: {m.sum()} requests, blocked {100 * blocked[m].mean():.2f}%, protocol refusal {100 * refused[m].mean():.2f}%, no answer {(status[m] == 0).sum()}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["wafi-semantic", "wafi-crs+semantic"])
