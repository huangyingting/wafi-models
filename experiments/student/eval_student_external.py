"""Score finished recipes on the external suites, alone and together with the WAF. Never use the output to choose a recipe.

    eval_student_external.py RUN ...

The cutoff comes from our own validation, so the false alarm rate on a suite can differ from the budget.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path
from collections import Counter
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from paths import DATASETS, OUT, WORK, add_dataset_packages

add_dataset_packages()
import numpy as np
from safetensors.torch import load_file
from wafi_datasets.core.http_wire import normalize_http_bytes
from wafi_datasets.core.registry import load_registry
from wafi_datasets.pipeline.replay import _load_suite_cases, load_baseline_config

from export_gateway_fields import BINARY, clean
from student_model import BUDGETS, DEVICE, Recipe, Referee, by_request
from train_student import RUNS

VERDICTS = WORK / "verdicts-v3"


def suites():
    """Name, labels, packets and the ids under which the WAF verdicts are stored."""
    cfg = load_registry(DATASETS)
    known = load_baseline_config(DATASETS)[0]["suites"]
    for name in ("blazehttp", "httpparams"):
        cases, _ = _load_suite_cases(cfg, name, known[name])
        ids, labels, packets = [], [], []
        for uid, label, raw in cases:
            p, _ = normalize_http_bytes(raw)
            if p is None:
                print(name, "skipped a request that does not parse, label", label)
                continue
            ids.append(uid)
            labels.append(label == "attack")
            packets.append({k: p.get(k) for k in ("method", "uri", "headers", "http_version", "body", "body_b64")})
        yield name, np.array(labels), packets, ids
    rows = [json.loads(line) for line in (WORK / "semantic-baseline/sets/csic.jsonl").open()]
    yield "csic", np.array([r["label"] == "attack" for r in rows]), [
        dict(method=r["method"], uri=r["path"], headers=r["headers"], http_version="HTTP/1.1", body=r["body"], body_b64=None) for r in rows], None


def split(packets):
    """Fields and decoded views, cut exactly as in `export_pool`."""
    table, fields, counts = {}, [], []
    with subprocess.Popen([BINARY, "--structured"], stdin=-1, stdout=-1) as proc:
        for p in packets:
            p["body"] = p["body"] or ""
            proc.stdin.write(json.dumps(p).encode("ascii") + b"\n")
            proc.stdin.flush()
            own = set()
            for f in json.loads(proc.stdout.readline())["fields"]:
                raw = clean(base64.b64decode(f["bytes_b64"]))
                if len(unquote(raw.decode("utf8", "replace"))) < 4:
                    continue
                if raw not in table:
                    views = {clean(base64.b64decode(d)) for path, d in f["views"] if not {"json", "xml"}.intersection(x.lower() for x in path)}
                    table[raw] = len(table), tuple(sorted(views - {raw}))
                own.add(table[raw][0])
            fields += sorted(own)
            counts.append(len(own))
        proc.stdin.close()
    values = list(table) + [v for _, views in table.values() for v in views]
    return (np.frombuffer(b"".join(values), np.uint8), np.array([len(v) for v in values]), np.array([len(v) for _, v in table.values()]),
            np.array(fields), np.array(counts))


def waf(name, ids):
    path = VERDICTS / f"wafi-crs+semantic__{name}.verdicts.jsonl.zst"
    lines = subprocess.run(["zstd", "-dc", path], capture_output=True, check=True).stdout.splitlines()
    status = {r["id"]: r["status"] for r in map(json.loads, lines)}
    print(name, "WAF answers", Counter(status[i] for i in ids).most_common(5))
    return np.array([status[i] == 403 for i in ids])


def main(find=lambda name: (name, RUNS, Recipe), out=OUT):
    referee = Referee()
    report = {}
    for name, attack, packets, ids in suites():
        data, lengths, views, fields, counts = split(packets)
        print(f"{name}: {attack.sum()} attacks, {(~attack).sum()} benign, {len(views)} values")
        rate = lambda hit: [round(100 * float(hit[attack].mean()), 2), round(100 * float(hit[~attack].mean()), 2)]
        blocked = waf(name, ids) if ids else None
        report[name] = {"waf": rate(blocked)} if ids else {}
        if ids:
            print("  WAF alone                    detected %5.1f  alarm %5.2f" % tuple(report[name]["waf"]))
        for arg in sys.argv[1:]:
            run, runs, kind = find(arg)
            rows = {b: [] for b in BUDGETS}
            for seed in (1, 2, 3):
                with np.load(runs / run / f"seed{seed}.npz") as f:
                    r, val = kind(**json.loads(str(f["recipe"]))), f["val"]
                model = r.model().to(DEVICE)
                model.load_state_dict(load_file(runs / run / f"seed{seed}.safetensors"))
                score = by_request(r.table(data, lengths, views).score(model, np.arange(len(views))), fields, counts)
                for b in BUDGETS:
                    hit = score > referee.cutoff(val[referee.benign], b, None)
                    rows[b].append(rate(hit) + (rate(hit | blocked) if ids else []))
            for b in BUDGETS:
                m = np.mean(rows[b], 0).round(2).tolist()
                report[name][f"{run} {b}"] = m
                print(f"  {run:16s} budget {100 * b:.1f}%  detected {m[0]:5.1f}  alarm {m[1]:5.2f}" + (f"  | with the WAF {m[2]:5.1f}  {m[3]:5.2f}" if ids else ""), flush=True)
    (out / "external.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
