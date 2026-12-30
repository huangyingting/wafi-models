"""Unified blind evaluation metrics across splits, 13 semantic languages, and hard-benign."""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_predictions(
    split_name: str,
    rows: List[Dict[str, Any]],
    probs: np.ndarray,
    thresholds: Dict[str, float],
    *,
    include_error_samples: bool = True,
) -> Dict[str, Any]:
    y = np.array([int(r["label"]) for r in rows], dtype=np.int32)
    is_hb = np.array([bool(r.get("is_hard_benign", False)) for r in rows], dtype=bool)
    pos = y == 1
    neg = y == 0
    hb = neg & is_hb
    has_both = bool(pos.any() and neg.any())

    out: Dict[str, Any] = {
        "split": split_name,
        "total": int(len(rows)),
        "attacks": int(pos.sum()),
        "benign": int(neg.sum()),
        "benign_hard": int(hb.sum()),
        "roc_auc": round(float(roc_auc_score(y, probs)), 5) if has_both else None,
        "pr_auc": round(float(average_precision_score(y, probs)), 5) if has_both else None,
        "at_thresholds": {},
    }

    for tname, thr in thresholds.items():
        pred = probs >= thr
        tpr = float((pred & pos).sum() / max(1, pos.sum()))
        fpr = float((pred & neg).sum() / max(1, neg.sum())) if neg.any() else 0.0
        hb_fpr = float((pred & hb).sum() / max(1, hb.sum())) if hb.any() else 0.0
        out["at_thresholds"][tname] = {
            "threshold": round(float(thr), 5),
            "recall_pct": round(tpr * 100.0, 2),
            "fpr_pct": round(fpr * 100.0, 3),
            "hard_benign_fpr_pct": round(hb_fpr * 100.0, 3),
        }

    ref_thr = thresholds.get("fpr_0.5pct", 0.5)
    lang_tot: collections.Counter[str] = collections.Counter()
    lang_hit: collections.Counter[str] = collections.Counter()
    for r, sc in zip(rows, probs):
        if int(r["label"]) == 1:
            hit = bool(sc >= ref_thr)
            for lg in r.get("langs") or ():
                lang_tot[lg] += 1
                if hit:
                    lang_hit[lg] += 1
    out["per_lang_recall_at_0.5pct_fpr"] = {
        lg: {
            "total": lang_tot[lg],
            "recall_pct": round(lang_hit[lg] * 100.0 / max(1, lang_tot[lg]), 2),
        }
        for lg in sorted(lang_tot)
    }

    if include_error_samples:
        fps: List[Tuple[float, Dict[str, Any]]] = []
        fns: List[Tuple[float, Dict[str, Any]]] = []
        for r, sc in zip(rows, probs):
            if int(r["label"]) == 0 and sc >= ref_thr:
                fps.append((float(sc), r))
            elif int(r["label"]) == 1 and sc < ref_thr:
                fns.append((float(sc), r))
        fps.sort(key=lambda x: -x[0])
        fns.sort(key=lambda x: x[0])
        out["top_false_positives"] = [
            {"score": round(sc, 4), "source": r.get("source", ""), "surface": r.get("surface", ""), "value": str(r.get("value", ""))[:140]}
            for sc, r in fps[:10]
        ]
        out["top_missed_attacks"] = [
            {"score": round(sc, 4), "source": r.get("source", ""), "langs": r.get("langs", []), "surface": r.get("surface", ""), "value": str(r.get("value", ""))[:140]}
            for sc, r in fns[:10]
        ]
    return out
