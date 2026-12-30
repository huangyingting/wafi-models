"""Fast CPU Char N-gram (3-5) TF-IDF + Logistic Regression QA baseline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from wafi_models.common.calibration import calibrate_fpr_thresholds
from wafi_models.common.data import load_ml_split
from wafi_models.common.metrics import evaluate_predictions


def run_tfidf_baseline(
    *,
    data_dir: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    max_features: int = 120000,
    alpha: float = 0.5,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    train_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="train")
    val_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="val")
    hold_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="locked_holdout")
    temp_rows = load_ml_split(data_dir=data_dir, hf_repo=hf_repo, split="eval_temporal")

    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tr = vec.fit_transform([r["model_input"] for r in train_rows])
    y_tr = np.array([int(r["label"]) for r in train_rows], dtype=np.int32)
    w_tr = np.array([float(r.get("sample_weight", 1.0)) for r in train_rows], dtype=np.float32)

    clf = LogisticRegression(C=(1.0 / max(1e-6, alpha)), max_iter=300, solver="lbfgs")
    clf.fit(X_tr, y_tr, sample_weight=w_tr)

    val_p = clf.predict_proba(vec.transform([r["model_input"] for r in val_rows]))[:, 1]
    val_y = np.array([int(r["label"]) for r in val_rows], dtype=np.int32)
    thrs = calibrate_fpr_thresholds(val_p, val_y)

    report = {
        "model": "char_ngram_3_5_tfidf_logreg",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "calibrated_on": "val",
        "thresholds": {k: round(v, 5) for k, v in thrs.items()},
        "val": evaluate_predictions("val", val_rows, val_p, thrs),
        "locked_holdout": evaluate_predictions(
            "locked_holdout",
            hold_rows,
            clf.predict_proba(vec.transform([r["model_input"] for r in hold_rows]))[:, 1],
            thrs,
        ),
        "eval_temporal": evaluate_predictions(
            "eval_temporal",
            temp_rows,
            clf.predict_proba(vec.transform([r["model_input"] for r in temp_rows]))[:, 1],
            thrs,
        ),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return report
