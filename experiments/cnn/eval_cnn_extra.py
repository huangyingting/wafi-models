"""Figures that do not decide the champion: long holdout attacks, and what a run adds to the deployed WAF.

    extra.py [student:]RUN ...

The WAF verdicts come from `eval_cnn_waf_replay.py`. A rescue is an attack that the WAF answers normally and the model scores above its cutoff.
New alarms are benign requests that the WAF lets through and the model does not.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import paths  # noqa: F401
from cnn_model import OUT
from paths import OUT as SHARED
from student_model import BUDGETS, Referee

PROFILES = "wafi-semantic", "wafi-crs+semantic"


def main():
    referee = Referee()
    waf = {}
    for name in PROFILES:
        with np.load(OUT / f"waf_{name}.npz") as f:
            assert (f["uid"] == referee.e["uid"]).all()
            waf[name] = f["blocked"] | f["refused"]
    table = {}
    for arg in sys.argv[1:]:
        folder = SHARED if arg.startswith("student:") else OUT
        name = arg.removeprefix("student:")
        rows = []
        for path in sorted((folder / "runs" / name).glob("seed?.npz")):
            with np.load(path) as f:
                run = {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
            row = {}
            for b in BUDGETS:
                seen, hold, cut = referee.hits(run, b, None)
                alarm = run["val"][referee.benign] > cut
                part = {"long holdout missed": ~hold[referee.h["target"] > 512], "holdout macro": referee.weight[1].T @ hold}
                for p, stopped in waf.items():
                    missed = ~stopped[referee.attack]
                    part[f"{p} rescued"] = seen[missed]
                    weight = referee.weight[0]
                    part[f"{p} macro before"], part[f"{p} macro with"] = weight.T @ ~missed, weight.T @ (~missed | seen)
                    part[f"{p} new alarms"] = alarm & ~stopped[referee.benign]
                row[str(b)] = {k: 100 * float(np.mean(v)) for k, v in part.items()}
            rows.append(row)
        table[arg] = {b: {k: round(float(np.mean([r[b][k] for r in rows])), 2) for k in rows[0][b]} for b in rows[0]}
        print(f"{arg} ({len(rows)} seeds)")
        for b, part in table[arg].items():
            print("  ", b, json.dumps(part))
    for p, stopped in waf.items():
        print(p, "misses", int((~stopped[referee.attack]).sum()), "of", len(referee.attack), "attacks; stops", int(stopped[referee.benign].sum()), "of",
              len(referee.benign), "benign requests")


if __name__ == "__main__":
    main()
