"""Locked external validation: diagnostic slices do not change decisions or thresholds."""
from collections import defaultdict
import csv,json,math
import numpy as np
from freeze_shell_cascade import P,DS,TEST,build,sha


def rate(n,total):
    return round(100*n/total,5)


def summarize(rows,rules):
    n=len(rows)
    routed=[x for x in rows if x[8] is not None]
    out=dict(n=n,routed=len(routed),routed_pct=rate(len(routed),n),incomplete=sum(r[3] for r in rows),
             request_hash_overlap=sum(r[4] for r in rows),previously_seen_query=sum(r[5] for r in rows),
             max_field_over512=sum(r[6] for r in rows))
    for name,subset,idx in (("total",rows,9),("from_fields",rows,10),("stage_1",rows,11),("routed_total",routed,9)):
        if subset:out[name+"_ms_p50_p95_p99"]=np.percentile([x[idx] for x in subset],[50,95,99]).round(4).tolist()
    for q,settings in rules["cutoffs"].items():
        direct=[r[7]>settings["student_direct"] for r in rows]
        cascade=[r[8] is not None and r[8]>settings["shift_gate"] for r in rows]
        hits=sum(cascade)
        out[q]=dict(flagged=hits,flagged_pct=rate(hits,n),not_forwarded=n-len(routed),
                    forwarded_not_flagged=len(routed)-hits,student_direct=sum(direct),student_pct=rate(sum(direct),n),
                    only_cascade=sum(y and not x for x,y in zip(direct,cascade)),
                    only_student=sum(x and not y for x,y in zip(direct,cascade)))
    return out


if __name__=="__main__":
    rules=build()
    assert rules==json.loads((P/"lock.json").read_text())
    assert sha(P/"lock.json")=="d521db838fb24762b732275d7c71760a33442c457cbfad60078f87f124c2c3b1"
    pools=defaultdict(list)
    for suite in ("blaze","csic","params","temporal"):
        for line in (P/f"{suite}.jsonl").open():
            row=json.loads(line)
            assert row[1]=="ok" and not row[4]
            assert (row[7]>rules["gate"])==(row[8] is not None)
            assert all(math.isfinite(x) for x in row[9:])
            pools[row[0]].append(row)
    assert {k:len(v) for k,v in pools.items()}==dict(blaze_white=33219,csic_normal=36000,params_normal=19304,
                                                     params_shell=89,temporal_shell=10)
    pools["normal_total"]=pools["blaze_white"]+pools["csic_normal"]+pools["params_normal"]
    pools["normal_over512"]=[r for r in pools["normal_total"] if r[6]]
    pools["normal_parse_incomplete"]=[r for r in pools["normal_total"] if r[3]]
    pools["params_unseen"]=[r for r in pools["params_shell"] if not r[5]]
    for grade in ("minimal_probe","strong_construct"):
        pools["temporal_"+grade]=[r for r in pools["temporal_shell"] if r[2]==grade]
    results={k:summarize(v,rules) for k,v in pools.items()}
    check=json.loads((P/"independent_cpu.json").read_text())
    for k in ("params_shell","params_unseen","temporal_shell"):
        for q in rules["cutoffs"]:
            assert check[k][q]["n"]==results[k]["n"]
    doc=dict(dataset_snapshot_id=rules["snapshot"],lock=rules,lock_sha256=sha(P/"lock.json"),
        code_sha256={p.name:sha(p) for p in P.glob("*.py")},
        inputs={"blazehttp_commit":"afc88a94d03db1cd52156c34c3c9c58053c9f658",
                "httpparams":sha(TEST/"attackset/httpparams-full.csv"),"csic":sha(TEST/"attackset/csic-normal-test.txt"),
                "temporal":sha(DS/"artifacts/02_splits/eval_temporal/attacks_in_scope.jsonl.zst")},
        protocol="No tuning. Each cohort scored independently. Normal = FPR, Shell = recall. Latency in wall ms per request; sequential Rust exporter and CPU inference, eight concurrent single-thread workers, plus separate one-worker repeat. Not live gateway latency.",
        notes="HttpParams uses the benchmark wrapper, not natural full requests. params_unseen removes exact ASCII-case/whitespace-normalized matches to any prior pilot field. Normal total is descriptive only. Temporal positives have a new time period, not a new provider. No Shell test had a field over 512 bytes.",
        results=results,single_worker_check=check)
    assert not results["params_shell"]["max_field_over512"] and not results["temporal_shell"]["max_field_over512"]
    (P/"report.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    with (P/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["suite","budget","n","reviewed","review_pct","student_flags","student_pct","cascade_flags",
                    "cascade_pct","not_reviewed","stage2_not_flagged","total_p50_ms","total_p95_ms","total_p99_ms"])
        for name,x in results.items():
            for q in rules["cutoffs"]:
                y=x[q]
                row=[name,q,x["n"],x["routed"],x["routed_pct"],y["student_direct"],y["student_pct"],y["flagged"],
                     y["flagged_pct"],y["not_forwarded"],y["forwarded_not_flagged"],*x["total_ms_p50_p95_p99"]]
                w.writerow(row)
                print(*row)
