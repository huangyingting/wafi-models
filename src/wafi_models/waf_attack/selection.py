"""Choose between candidates on `val`, and only there.

The first line of the table decides: attacks from sources that never enter training. Values from sources that training
knows flatter every change to the data; v5 gained 7.7 points there and 1.9 points on a fresh exam.
"""

from __future__ import annotations

import collections
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from wafi_models.common.data import load_ml_split
from wafi_models.waf_attack.mutate import TEST_MUTATORS, evasion_rate
from wafi_models.waf_attack.student_ngram_mlp import StudentScorer

BUDGETS = (0.001, 0.005)
_SLOT = "[SLOT:BODY_ARG] [METHOD:POST] "


def _masks(rows: List[Dict[str, Any]], train_sources: set[str]) -> Dict[str, np.ndarray]:
    attack = np.array([int(r["label"]) == 1 for r in rows])
    source = np.array([r["source"] for r in rows])
    unseen = np.array([r["source"] not in train_sources for r in rows])
    novel = np.array([(r["train_similarity"] if r["train_similarity"] is not None else 9.0) < 0.5 for r in rows])
    out = {
        "attacks from unseen sources": attack & unseen,
        "attacks without a near-duplicate in train": attack & novel,
        "all attacks": attack,
        "FALSE ALARM hard benign": ~attack & np.array([bool(r["is_hard_benign"]) for r in rows]),
        "FALSE ALARM benign from unseen sources": ~attack & unseen,
    }
    families = collections.Counter(lang for r in rows if int(r["label"]) == 1 and len(r["langs"]) < 6 for lang in r["langs"])
    for lang, _n in families.most_common():
        out[f"family {lang}"] = attack & np.array([lang in r["langs"] and len(r["langs"]) < 6 for r in rows])
    return {k: m for k, m in out.items() if m.any() and len(set(source[m])) > 0}


def _payloads(rows: List[Dict[str, Any]], n: int) -> List[str]:
    values = [
        r["value"] for r in rows
        if int(r["label"]) == 1 and "sql" in r["langs"] and len(r["langs"]) <= 2 and 12 <= len(r["value"]) <= 180
        and "%" not in r["value"] and re.search(r"\b(or|and|union|select)\b", r["value"], re.I)
    ]
    return random.Random(5).sample(values, min(n, len(values)))


def load_formats(path: Path) -> Dict[str, List[str]]:
    """Hand-written ordinary values by kind: `wafi-datasets/registry/benign_formats.tsv`."""
    out: Dict[str, List[str]] = {}
    for line in path.read_text("utf-8").splitlines():
        if line and not line.startswith("#"):
            kind, slot, value = line.split("\t", 2)
            slot = {"json": "body_arg"}.get(slot, slot).upper()
            method = "POST" if slot in ("BODY_ARG", "RAW_BODY") else "GET"
            out.setdefault(kind, []).append(f"[SLOT:{slot}] [METHOD:{method}] {json.loads(value)}")
    return out


def difference(
    old: List[np.ndarray], new: List[np.ndarray], benign: np.ndarray, target: np.ndarray, budget: float, draws: int = 400
) -> Dict[str, Any]:
    """`new` minus `old` on `target`, in points, with a 95% interval over seeds, target values *and* the threshold.

    At a budget of 0.1% about thirty benign values set the threshold, so it is as uncertain as the recall itself.
    """
    rng = np.random.default_rng(0)
    b, t = np.flatnonzero(benign), np.flatnonzero(target)
    diffs = np.empty(draws)
    for i in range(draws):
        bi, ti = rng.choice(b, len(b)), rng.choice(t, len(t))
        rates = [float((p[ti] > np.quantile(p[bi], 1 - budget)).mean()) for p in (new[rng.integers(len(new))], old[rng.integers(len(old))])]
        diffs[i] = 100 * (rates[0] - rates[1])
    low, high = np.quantile(diffs, (0.025, 0.975))
    return {"difference": round(float(diffs.mean()), 1), "interval": [round(float(low), 1), round(float(high), 1)], "clear": bool(low > 0 or high < 0)}


def run_select(
    models: Dict[str, List[Path]], *, data_dir: Path, out_path: Path | None = None, evasion_samples: int = 200, formats: Path | None = None
) -> Dict[str, Any]:
    rows = load_ml_split(data_dir=data_dir, split="val")
    train_sources = {r["source"] for r in load_ml_split(data_dir=data_dir, split="train")}
    masks = _masks(rows, train_sources)
    benign = np.array([int(r["label"]) == 0 for r in rows])
    texts, payloads = [r["model_input"] for r in rows], _payloads(rows, evasion_samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Any] = {"values": {k: int(m.sum()) for k, m in masks.items()}, "models": {}}
    ordinary = load_formats(formats) if formats else {}
    report["values"].update({f"FORMAT {k}": len(v) for k, v in ordinary.items()})
    if ordinary:
        report["values"]["FALSE ALARM ordinary formats"] = sum(map(len, ordinary.values()))
    scores: Dict[str, List[np.ndarray]] = {}
    with ProcessPoolExecutor(12) as pool:
        for name, dirs in models.items():
            seeds: Dict[str, List[List[float]]] = collections.defaultdict(list)
            for d in dirs:
                scorer = StudentScorer(d, device, pool)
                p = scorer(texts)
                scores.setdefault(name, []).append(p)
                limits = [float(np.quantile(p[benign], 1 - b)) for b in BUDGETS]
                for k, m in masks.items():
                    seeds[k].append([100 * float((p[m] > t).mean()) for t in limits])
                if ordinary:
                    by_kind = {k: scorer(v) for k, v in ordinary.items()}
                    seeds["FALSE ALARM ordinary formats"].append([100 * float((np.concatenate(list(by_kind.values())) > t).mean()) for t in limits])
                    for k, s in by_kind.items():
                        seeds[f"FORMAT {k}"].append([100 * float((s > t).mean()) for t in limits])
                for kind in ("append_words", "all"):
                    e = evasion_rate(payloads, lambda vs, s=scorer: s([_SLOT + v for v in vs]), limits[1], TEST_MUTATORS[kind])
                    seeds[f"EVADED {kind}"].append([float("nan"), e["evaded_pct"]])
            report["models"][name] = {
                k: {"0.1%": [round(x, 1) for x in (np.mean(v, 0)[0], min(r[0] for r in v), max(r[0] for r in v))],
                    "0.5%": [round(x, 1) for x in (np.mean(v, 0)[1], min(r[1] for r in v), max(r[1] for r in v))]}
                for k, v in seeds.items()
            }
    first = next(iter(models))
    report["differences"] = {
        f"{first} -> {name}": {
            k: {f"{100 * budget:g}%": difference(scores[first], scores[name], benign, masks[k], budget) for budget in BUDGETS}
            for k in ("attacks from unseen sources", "attacks without a near-duplicate in train") if k in masks
        }
        for name in models if name != first
    }
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    return report


def summarize_selection(report: Dict[str, Any]) -> str:
    names = list(report["models"])
    lines = ["%-44s %6s  " % ("0.1% / 0.5% budget, mean of seeds", "n") + "  ".join("%-15s" % n for n in names)]
    for k in next(iter(report["models"].values())):
        cells = []
        for n in names:
            v = report["models"][n][k]
            first = "  -  " if np.isnan(v["0.1%"][0]) else "%5.1f" % v["0.1%"][0]
            cells.append("%-15s" % f"{first} / {v['0.5%'][0]:5.1f}")
        lines.append("%-44s %6s  " % (k, report["values"].get(k, "")) + "  ".join(cells))
    for pair, rows in report.get("differences", {}).items():
        for k, by_budget in rows.items():
            for budget, d in by_budget.items():
                verdict = "clear" if d["clear"] else "not distinguishable"
                lines.append(f"{pair}, {k} at {budget}: {d['difference']:+.1f} [{d['interval'][0]:+.1f}, {d['interval'][1]:+.1f}] {verdict}")
    return "\n".join(lines)
