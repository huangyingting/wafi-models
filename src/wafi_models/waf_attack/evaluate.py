"""One evaluation for every WAF attack model: same requests, same false-positive budget, same evasion tests.

A request is scored as the maximum over its fields. Thresholds come from benign `val` *requests*, not single values,
because one request carries many fields and any of them can raise a false alarm.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wafi_models.common.data import load_ml_split
from wafi_models.waf_attack.mutate import TEST_MUTATORS, evasion_rate
from wafi_models.waf_attack.student_ngram_mlp import StudentScorer
from wafi_models.waf_attack.teacher_deberta import TeacherScorer


Scorer = Callable[[Sequence[str]], np.ndarray]
FPR_TARGETS = (0.001, 0.005, 0.01)
ATTACK_SUITES = ("blazehttp", "httpparams", "eval_temporal_cves", "eval_fresh_attacks", "eval_2026_attacks", "holdout_attacks")
BENIGN_SUITES = ("blazehttp", "httpparams", "eval_fresh_benign", "eval_2026_benign", "holdout_benign_hard")
DROPPED_HEADERS = frozenset(
    ("host", "connection", "content-length", "accept-encoding", "sec-ch-ua", "sec-ch-ua-mobile", "sec-ch-ua-platform")
)
MAX_VALUE_CHARS = 16384
_SLOT = "[SLOT:BODY_ARG] [METHOD:POST] "


class Requests:
    """Field values of many requests, flattened, with the owner of every value."""

    def __init__(self, ids: List[str], labels: List[bool], fields: List[List[str]]) -> None:
        self.ids = ids
        self.is_attack = np.array(labels, dtype=bool)
        self.texts = [t for f in fields for t in f]
        self.owner = np.repeat(np.arange(len(fields)), [len(f) for f in fields])

    def score(self, scorer: Scorer) -> np.ndarray:
        return self.score_with_cause(scorer)[0]

    def score_with_cause(self, scorer: Scorer) -> Tuple[np.ndarray, np.ndarray]:
        """The highest score of every request, and which value reached it (-1 for a request without values)."""
        best, cause = np.zeros(len(self.ids), dtype=np.float64), np.full(len(self.ids), -1)
        if self.texts:
            scores = np.asarray(scorer(self.texts), dtype=np.float64)
            np.maximum.at(best, self.owner, scores)
            top = np.flatnonzero(scores == best[self.owner])[::-1]
            cause[self.owner[top]] = top
        return best, cause


def _datasets(repo: Optional[Path]) -> Any:
    if repo is not None:
        sys.path.insert(0, str((repo / "src").resolve()))
    import wafi_datasets.core.http_wire as wire
    import wafi_datasets.core.registry as registry
    import wafi_datasets.pipeline.ml_export as export
    import wafi_datasets.pipeline.replay as replay

    return wire, registry, export, replay


def _model_inputs(rec: Dict[str, Any], wire: Any, export: Any) -> List[str]:
    """Same extraction as the dataset export. Long values are shortened to head and tail, never skipped."""
    out: List[str] = []
    for surface, key, value in export.extract_http_values(rec, set(DROPPED_HEADERS)):
        if len(value) < 2:
            continue
        if len(value) > MAX_VALUE_CHARS:
            value = value[: MAX_VALUE_CHARS - 4096] + value[-4096:]
        clean = export._clean_utf8(wire.strip_anon_tokens(value))
        out.append(export.format_model_input(surface, rec["method"], key, clean, include_param_key=False))
    return out


def load_suites(datasets_repo: Path, raw_root: Path, calibration_requests: int) -> Dict[str, Requests]:
    wire, registry, export, replay = _datasets(datasets_repo)
    cfg = registry.load_registry(repo_root=datasets_repo, raw_root_override=raw_root)
    base, _ = replay.load_baseline_config(cfg.repo_root)
    suites: Dict[str, Requests] = {}
    for name in dict.fromkeys(ATTACK_SUITES + BENIGN_SUITES):
        ids, labels, fields = [], [], []
        for cid, label, raw in replay._load_suite_cases(cfg, name, base["suites"][name], full=False)[0]:
            parsed, err = wire.normalize_http_bytes(raw)
            ids.append(cid)
            labels.append(label == "attack")
            fields.append(_model_inputs(parsed, wire, export) if parsed is not None and not err else [])
        suites[name] = Requests(ids, labels, fields)
    shares = {"openappsec_legit": 0.25, "wamm": 0.15, "*": 0.08}
    records = export._sample_benign_by_source(
        [cfg.data_root / "02_splits" / "val" / "benign_full.jsonl.zst"], shares, calibration_requests, "calibration"
    )
    suites["calibration"] = Requests(
        [r["id"] for r in records], [False] * len(records), [_model_inputs(r, wire, export) for r in records]
    )
    return suites


def _interval(hits: np.ndarray, rng: np.random.Generator) -> List[float]:
    """Percentage with a 95% bootstrap interval."""
    n = len(hits)
    if n == 0:
        return []
    draws = rng.binomial(n, hits.mean(), size=2000) / n
    return [round(100 * float(x), 2) for x in (hits.mean(), *np.quantile(draws, (0.025, 0.975)))]


def _source(case_id: str) -> str:
    return case_id.split(":", 1)[0]


def _site(case_id: str) -> str:
    """Site, host or repository of a request where the source names one, else the request itself."""
    parts = case_id.split(":")
    return ":".join(parts[:2]) if len(parts) > 2 else case_id


def _by_source(req: Requests, hits: np.ndarray, attack: bool) -> Dict[str, float]:
    groups: Dict[str, List[bool]] = defaultdict(list)
    for cid, is_attack, hit in zip(req.ids, req.is_attack, hits):
        if is_attack == attack:
            groups[_source(cid)].append(bool(hit))
    return {k: round(100 * float(np.mean(v)), 2) for k, v in sorted(groups.items())} if len(groups) > 1 else {}


def _threshold(benign_scores: np.ndarray, fpr: float) -> float:
    ranked = np.sort(benign_scores)[::-1]
    return float(np.nextafter(ranked[int(fpr * len(ranked))], 2.0))


def load_engine(verdict_dir: Path, engine: str, suites: Dict[str, Requests]) -> Dict[str, np.ndarray]:
    from wafi_datasets.core.io_zstd import iter_jsonl_zst

    out: Dict[str, np.ndarray] = {}
    for name, req in suites.items():
        path = verdict_dir / f"{engine}__{name}.verdicts.jsonl.zst"
        if path.is_file():
            status = {r["id"]: r["status"] for r in iter_jsonl_zst(path)}
            out[name] = np.array([status.get(i, 0) in (400, 403, 413) for i in req.ids], dtype=bool)
    return out


class EvasionTest:
    """Hides or rewrites held-out attacks; the padding text is drawn from sources that training never sees."""

    def __init__(self, holdout: List[Dict[str, Any]], suites: Dict[str, Requests], n: int, seed: int = 21) -> None:
        rng = random.Random(seed)
        families = {"sql", "xss", "shell", "path", "template", "lookup"}
        attacks = [
            r for r in holdout
            if int(r["label"]) == 1 and 12 <= len(r["value"]) <= 180 and families & set(r["langs"]) and len(r["langs"]) < 6
        ]
        benign = [t.split("] ", 2)[-1] for t in suites["eval_fresh_benign"].texts if "SLOT:BODY_ARG" in t]
        benign = [b for b in benign if 30 <= len(b) <= 600]
        self.padded: Dict[str, Tuple[List[str], List[str]]] = {}
        for kib in (4, 14):
            hidden, clean = [], []
            for r in rng.sample(attacks, min(n, len(attacks))):
                text = ""
                while len(text) < kib * 1024:
                    text += rng.choice(benign) + "\n"
                cut = rng.randint(0, len(text))
                hidden.append(f"{_SLOT}{text[:cut]} {r['value']} {text[cut:]}")
                clean.append(_SLOT + text)
            self.padded[f"{kib}KiB"] = (hidden, clean)
        sql = [
            r["value"] for r in attacks
            if "sql" in r["langs"] and len(r["langs"]) <= 2 and "%" not in r["value"]
            and re.search(r"\b(or|and|union|select)\b", r["value"], re.I)
        ]
        self.sql = rng.sample(sql, min(n, len(sql)))

    def run(self, scorer: Scorer, threshold: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {"padding": {}, "rewrites": {}}
        for name, (hidden, clean) in self.padded.items():
            out["padding"][name] = {
                "tpr_pct": round(100 * float((scorer(hidden) >= threshold).mean()), 1),
                "fpr_pct": round(100 * float((scorer(clean) >= threshold).mean()), 1),
            }
        for name, mutators in TEST_MUTATORS.items():
            out["rewrites"][name] = evasion_rate(
                self.sql, lambda vs: scorer([_SLOT + v for v in vs]), threshold, mutators
            )
        return out


def clean_addresses(datasets_repo: Path, export: Any) -> List[str]:
    """Attack URLs of the holdout with the injection cut off, without addresses that training knows.

    Nothing harmful is left, so every alarm means that a model has learned to fear an address instead of an attack.
    """
    data_dir = datasets_repo / "artifacts/03_ml/semantic_cascade_v1"
    found: Dict[str, set[str]] = {}
    for split in ("train", "locked_holdout"):
        rows = load_ml_split(data_dir=data_dir, split=split)
        found[split] = {a for r in rows if int(r["label"]) == 1 and (a := export.clean_address(r["value"]))}
    return [f"[SLOT:URI_PATH] [METHOD:GET] {a}" for a in sorted(found["locked_holdout"] - found["train"])]


def ordinary_formats(datasets_repo: Path) -> Dict[str, List[str]]:
    """Ordinary content in formats that attacks also use, by kind (split `eval_formats`). Every alarm is false."""
    out: Dict[str, List[str]] = {}
    for r in load_ml_split(data_dir=datasets_repo / "artifacts/03_ml/semantic_cascade_v1", split="eval_formats"):
        out.setdefault(r["split_group"].removeprefix("format_twin:"), []).append(r["model_input"])
    return dict(sorted(out.items()))


Hits = Dict[Tuple[float, str], np.ndarray]


def compare_models(old: List[Hits], new: List[Hits], suites: Dict[str, Requests], draws: int = 2000) -> Dict[str, Any]:
    """Difference between two models on the same requests, with a 95% interval over sites *and* seeds.

    An interval that contains zero means that the exam cannot tell the two models apart. Requests of one site are drawn
    together: one cookie that every page of a shop sends once turned a single false alarm into 116.
    """
    rng = np.random.default_rng(0)
    out: Dict[str, Any] = {}
    for fpr, name in old[0]:
        for kind, wanted in (("tpr", True), ("fpr", False)):
            mask = suites[name].is_attack == wanted
            n = int(mask.sum())
            if n == 0 or name not in (ATTACK_SUITES if wanted else BENIGN_SUITES):
                continue
            a = np.stack([h[fpr, name][mask] for h in old]).astype(np.float32)
            b = np.stack([h[fpr, name][mask] for h in new]).astype(np.float32)
            sites, site = np.unique([_site(suites[name].ids[i]) for i in np.flatnonzero(mask)], return_inverse=True)
            size = np.bincount(site, minlength=len(sites)).astype(np.float64)
            hits_a, hits_b = (np.stack([np.bincount(site, weights=row, minlength=len(sites)) for row in m]) for m in (a, b))
            diffs = np.empty(draws)
            for i in range(draws):
                drawn = np.bincount(rng.integers(0, len(sites), len(sites)), minlength=len(sites))
                pick_a, pick_b = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
                diffs[i] = ((hits_b[pick_b].mean(0) - hits_a[pick_a].mean(0)) @ drawn) / (size @ drawn)
            low, high = np.quantile(diffs, (0.025, 0.975))
            out.setdefault(f"{100 * fpr:g}%", {}).setdefault(kind, {})[name] = {
                "difference": round(100 * float(b.mean() - a.mean()), 2),
                "interval": [round(100 * float(low), 2), round(100 * float(high), 2)],
                "clear": bool(low > 0 or high < 0),
            }
    return out


def evaluate_scorer(
    scorer: Scorer,
    suites: Dict[str, Requests],
    engine: Dict[str, np.ndarray],
    evasion: Optional[EvasionTest],
    addresses: Sequence[str] = (),
    hits_out: Optional[Hits] = None,
    formats: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(0)
    scored = {name: req.score_with_cause(scorer) for name, req in suites.items()}
    scores = {name: s for name, (s, _cause) in scored.items()}
    address_scores = scorer(addresses) if addresses else np.zeros(0)
    format_scores = {kind: scorer(texts) for kind, texts in (formats or {}).items()}
    budgets: Dict[str, Any] = {}
    for fpr in FPR_TARGETS:
        t = _threshold(scores["calibration"], fpr)
        row: Dict[str, Any] = {"threshold": round(t, 6), "tpr": {}, "fpr": {}, "tpr_by_source": {}, "fpr_by_source": {}}
        for name in ATTACK_SUITES:
            req, hits = suites[name], scores[name] >= t
            row["tpr"][name] = _interval(hits[req.is_attack], rng)
            if by := _by_source(req, hits, True):
                row["tpr_by_source"][name] = by
            if name in engine:
                own = engine[name][req.is_attack]
                row.setdefault("with_engine_tpr", {})[name] = {
                    "engine": round(100 * float(own.mean()), 2),
                    "engine_or_model": round(100 * float((own | hits[req.is_attack]).mean()), 2),
                }
        for name in BENIGN_SUITES:
            req, hits = suites[name], scores[name] >= t
            row["fpr"][name] = _interval(hits[~req.is_attack], rng)
            blocked = np.flatnonzero(hits & ~req.is_attack)
            row.setdefault("distinct_false_alarms", {})[name] = len({req.texts[scored[name][1][i]] for i in blocked})
            if by := _by_source(req, hits, False):
                row["fpr_by_source"][name] = by
            if name in engine:
                own = engine[name][~req.is_attack]
                row.setdefault("with_engine_fpr", {})[name] = {
                    "engine": round(100 * float(own.mean()), 2),
                    "engine_or_model": round(100 * float((own | hits[~req.is_attack]).mean()), 2),
                }
        if len(address_scores):
            row["clean_address_alarm_pct"] = round(100 * float((address_scores >= t).mean()), 2)
        if format_scores:
            row["format_alarm_pct"] = {
                "all": round(100 * float((np.concatenate(list(format_scores.values())) >= t).mean()), 2),
                **{kind: round(100 * float((s >= t).mean()), 2) for kind, s in format_scores.items()},
            }
        if hits_out is not None:
            hits_out.update({(fpr, name): s >= t for name, s in scores.items()})
        if evasion is not None and fpr == 0.005:
            row["evasion"] = evasion.run(scorer, t)
        budgets[f"{100 * fpr:g}%"] = row
    return budgets


def load_scorer(model_dir: Path, device: torch.device, pool: ProcessPoolExecutor) -> Scorer:
    if (model_dir / "student_config.json").is_file():
        return StudentScorer(model_dir, device, pool)
    return TeacherScorer(model_dir, device)


def _mean_over_seeds(runs: List[Any]) -> Any:
    """Average numbers across seeds and keep the spread as `[mean, min, max]` for scalars."""
    first = runs[0]
    if isinstance(first, dict):
        return {k: _mean_over_seeds([r[k] for r in runs if k in r]) for k in first}
    if isinstance(first, list):
        vals = [r[0] for r in runs if r]
        return [round(float(np.mean(vals)), 2), min(vals), max(vals)] if vals else []
    return round(float(np.mean(runs)), 3)


def run_evaluate(
    models: Dict[str, List[Path]],
    *,
    datasets_repo: Path,
    raw_root: Path,
    engine_verdicts: Optional[Path] = None,
    engine: str = "wafi-semantic",
    calibration_requests: int = 40000,
    evasion_samples: int = 200,
    out_path: Optional[Path] = None,
    extra_scorers: Optional[Dict[str, Scorer]] = None,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suites = load_suites(datasets_repo, raw_root, calibration_requests)
    verdicts = load_engine(engine_verdicts, engine, suites) if engine_verdicts else {}
    holdout = load_ml_split(data_dir=datasets_repo / "artifacts/03_ml/semantic_cascade_v1", split="locked_holdout")
    evasion = EvasionTest(holdout, suites, evasion_samples)
    addresses = clean_addresses(datasets_repo, _datasets(datasets_repo)[2])
    formats = ordinary_formats(datasets_repo)
    hits: Dict[str, List[Hits]] = {}
    report: Dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threshold_source": "benign val requests",
        "engine": engine if verdicts else None,
        "requests": {
            k: {"attack": int(v.is_attack.sum()), "benign": int((~v.is_attack).sum())} for k, v in suites.items()
        },
        "models": {},
    }
    with ProcessPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
        for name, dirs in models.items():
            hits[name] = [{} for _ in dirs]
            runs = [
                evaluate_scorer(load_scorer(d, device, pool), suites, verdicts, evasion, addresses, h, formats)
                for d, h in zip(dirs, hits[name])
            ]
            report["models"][name] = {
                "seeds": len(runs), "budgets": _mean_over_seeds(runs) if len(runs) > 1 else runs[0], "runs": runs,
            }
            print(f"[evaluate] {name}: {len(runs)} run(s) done", flush=True)
        for name, scorer in (extra_scorers or {}).items():
            run = evaluate_scorer(scorer, suites, verdicts, evasion, addresses, None, formats)
            report["models"][name] = {"seeds": 1, "budgets": run, "runs": [run]}
            print(f"[evaluate] {name}: done", flush=True)
    names = list(models)
    report["clean_addresses"] = len(addresses)
    report["ordinary_formats"] = {kind: len(texts) for kind, texts in formats.items()}
    report["comparisons"] = {f"{a} -> {b}": compare_models(hits[a], hits[b], suites) for a, b in zip(names, names[1:])}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    return report


def summarize(report: Dict[str, Any], budget: str = "0.5%") -> str:
    lines = []
    for name, m in report["models"].items():
        b = m["budgets"][budget]
        lines.append(f"{name} ({m['seeds']} seed(s)) @ {budget} val-request FPR")
        lines.append("  TPR  " + "  ".join(f"{k}={v[0]}" for k, v in b["tpr"].items()))
        lines.append("  FPR  " + "  ".join(f"{k}={v[0]}" for k, v in b["fpr"].items() if v))
        for k in ("tpr_by_source", "fpr_by_source"):
            for suite, v in b[k].items():
                if suite.startswith(("eval_fresh", "eval_2026")):
                    lines.append(f"  {suite}: {v}")
        if "with_engine_tpr" in b:
            lines.append("  with engine  " + "  ".join(f"{k}={v['engine']}->{v['engine_or_model']}" for k, v in b["with_engine_tpr"].items()))
            lines.append("  engine FPR   " + "  ".join(f"{k}={v['engine']}->{v['engine_or_model']}" for k, v in b["with_engine_fpr"].items()))
        lines.append("  different values behind the false alarms  " + "  ".join(f"{k}={v}" for k, v in b["distinct_false_alarms"].items()))
        if "clean_address_alarm_pct" in b:
            lines.append(f"  alarm on clean addresses {b['clean_address_alarm_pct']}%")
        if "format_alarm_pct" in b:
            lines.append("  alarm on ordinary formats  " + "  ".join(f"{k}={v}" for k, v in b["format_alarm_pct"].items()))
        if "evasion" in b:
            lines.append(f"  padding {b['evasion']['padding']}")
            lines.append("  evaded  " + "  ".join(f"{k}={v['evaded_pct']}" for k, v in b["evasion"]["rewrites"].items()))
    for pair, table in (report.get("comparisons") or {}).items():
        for kind, rows in table.get(budget, {}).items():
            for suite, d in rows.items():
                verdict = "clear" if d["clear"] else "not distinguishable"
                lines.append(f"{pair} {kind.upper()} {suite}: {d['difference']:+.2f} [{d['interval'][0]:+.2f}, {d['interval'][1]:+.2f}] {verdict}")
    return "\n".join(lines)
