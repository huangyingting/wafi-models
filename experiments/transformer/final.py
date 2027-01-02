"""The champions of all paths side by side. Written once, after every path was closed; never used to choose a recipe.

    final.py confirm     both halves of validation, every pair compared
    final.py external    external suites
"""
import json
import sys
from itertools import combinations

from close import find
from common import WORK

OUT = WORK / "final"
NAMES = ["k2_splicehard", "cnn:u1_k2data", "student:t2_pad3"]


def confirm():
    from judge_request import load
    from lib import BUDGETS, Referee
    from run import mean

    half = {"select": Referee(), "confirm": Referee(confirm=True)}
    runs = {}
    for n in NAMES:
        name, folder, _ = find(n)
        runs[n] = [load(name, s, folder) for s in (1, 2, 3)]
    doc = {}
    for h, referee in half.items():
        doc[h] = {n: mean([referee.report(x) for x in seeds]) for n, seeds in runs.items()}
        doc[h]["pairs"] = {f"{a} minus {b}": referee.compare(runs[a], runs[b]) for a, b in combinations(NAMES, 2)}
    sel, fin = half.values()
    for n, seeds in runs.items():
        doc["confirm"][n]["cutoff_from_select"] = {
            str(b): mean([dict(alarm=100 * float((x["val"][fin.benign] > c).mean()), detected=100 * float((x["val"][fin.attack] > c).mean()))
                          for x in seeds for c in [sel.cutoff(x["val"][sel.benign], b, None)]]) for b in BUDGETS}
    (OUT / "confirm.json").write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "confirm":
        confirm()
    else:
        from external import main

        sys.argv[1:] = NAMES
        main(find, OUT)
