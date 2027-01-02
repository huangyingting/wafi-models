"""Aggregate only: no raw headers, cookies or sample text in reports."""
from collections import Counter
import sys
import json
import numpy as np
from eval_group_calibration import VARIANTS, masks, load, evaluate, read, W


def causes(rows,fields,m,scores):
    d,req,target = evaluate(rows,m,scores)
    result = []
    for seed, cutoff in enumerate(d["0.005"]["cutoff_logits"]):
        flagged = (req[seed]>cutoff)
        bad = np.nonzero(m["benign"] & flagged)[0]
        tops = []
        for i in bad:
            ids = rows[i]["fields"]
            tops.append(ids[scores[seed,ids].argmax()])
        by_field = Counter(tops)
        top, count = by_field.most_common(1)[0] if tops else (None,0)
        result.append(dict(count=len(tops), groups=len({rows[i]["group"] for i in bad}),
                           cal_above=int((req[seed,m["calibration"]]>cutoff).sum()),
                           cal_equal=int((req[seed,m["calibration"]]==cutoff).sum()),
                           distinct=len(by_field), categories=dict(Counter(fields[i]["slot"] for i in tops)),
                           biggest=count, slot=fields[top]["slot"] if tops else None,
                           size=fields[top]["length"] if tops else 0,
                           biggest_groups=len({rows[i]["group"] for i,t in zip(bad,tops) if t==top}),
                           other_field_only=int((m["attacks"] & flagged & (target[seed]<=cutoff)).sum())))
    return result


def sensitivity(rows,m,req):
    """Diagnostic only: remove one *calibration group* at a time, never an evaluation request."""
    idx=np.flatnonzero(m["calibration"])
    groups=np.array([r["group"] for r in rows])[idx]
    total=Counter(groups)
    out=[]
    for seed,z in enumerate(req):
        rank=np.argsort(-z[idx])
        ordered=z[idx][rank]
        base=ordered[int(len(ordered)*.005)]
        # Only groups tied with or above this boundary can lower it.
        tied=set(groups[rank][ordered>=base])
        thresholds=[base]
        for g,size in total.items():
            remaining=ordered[groups[rank]!=g] if g in tied else ordered
            thresholds.append(remaining[int((len(idx)-size)*.005)])
        low,high=min(thresholds),max(thresholds)
        out.append(dict(seed=seed+1,
                        recall_range=[round(float((z[m["attacks"]]>t).mean()*100),3) for t in (high,low)],
                        fp_range=[round(float((z[m["benign"]]>t).mean()*100),3) for t in (high,low)]))
    return out


def shortcut_audit(fit,validation):
    audits={}
    for name,desc in [
            ("carrier",lambda x:x["context"].split()[0]),
            ("structure_without_lexical_type",lambda x:x["context"].split(" value")[0].split(" name")[0]),
            ("structure_and_lexical_type",lambda x:x["context"])]:
        pos=Counter(desc(x) for x in fit if x["label"])
        neg=Counter(desc(x) for x in fit if not x["label"])
        labels=np.array([x["label"] for x in validation],bool)
        scores=[(pos[k]+1)/(pos[k]+neg[k]+3) for k in map(desc,validation)]
        _,inv,n=np.unique(scores,return_inverse=True,return_counts=True)
        ranks=(np.cumsum(n)-(n-1)/2)[inv]
        a,b=int(labels.sum()),int((~labels).sum())
        audits[name]=round(float((ranks[labels].sum()-a*(a+1)/2)/(a*b)),4)
    return audits


if __name__=="__main__":
    rows,fields=read("requests"),read("score")
    selection=[x for x in read("val_examples") if not rows[x["owner"]]["calibration"]]
    report={"label_only_auc":shortcut_audit(read("fit"),selection)}
    assert report["label_only_auc"]["carrier"]==.5
    print(report)
    m=masks(rows)
    for name in sys.argv[1:] or VARIANTS:
        scores=load(name,fields)
        report[name]=causes(rows,fields,m,scores)
        report[name+"_sensitivity"]=sensitivity(rows,m,evaluate(rows,m,scores)[1])
        print(name,[(d["count"],d["distinct"],d["slot"],d["biggest"]) for d in report[name]])
    if not sys.argv[1:]:
        (W/"diagnostics.json").write_text(json.dumps(report,indent=2)+"\n")
