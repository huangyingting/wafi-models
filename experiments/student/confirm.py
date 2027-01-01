"""The one look at the confirmation half: the final champion against the starting recipe. Other names are shown, never chosen from.

    confirm.py CHAMPION START [OTHER ...]

Also applies the cutoff set on the selection half to the confirmation half, as a deployment would.
"""
import json
import sys

import numpy as np

from common import OUT
from judge_request import load
from lib import BUDGETS, Referee
from run import RUNS, mean, show


def main(find=lambda name: (name, RUNS), out=OUT):
    names = sys.argv[1:]
    select, final = Referee(), Referee(confirm=True)
    runs = {n: [load(find(n)[0], s, find(n)[1]) for s in (1, 2, 3)] for n in names}
    doc = {}
    for n, seeds in runs.items():
        doc[n] = dict(mean([final.report(x) for x in seeds]), fixed={})
        show(n, doc[n])
        for b in BUDGETS:
            rows = []
            for x in seeds:
                cut = select.cutoff(x["val"][select.benign], b, None)
                hit, long = x["val"][final.attack] > cut, final.e["target"][final.attack] > 512
                rows.append([100 * (final.weight[0].T @ hit).mean(), 100 * hit.mean(), 100 * (~hit[long]).mean(), 100 * (x["val"][final.benign] > cut).mean()])
            doc[n]["fixed"][str(b)] = m = np.mean(rows, 0).round(3).tolist()
            print(f"  cutoff from the selection half, budget {100 * b:.1f}%: macro {m[0]:.1f}  detected {m[1]:.1f}  long miss {m[2]:.1f}  alarm {m[3]:.3f}")
    doc["difference"] = final.compare(runs[names[0]], runs[names[1]])
    print("long attacks", int((final.e["target"][final.attack] > 512).sum()), "difference", doc["difference"])
    (out / "confirm.json").write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
