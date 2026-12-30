"""Validation-only Temperature Scaling and FPR-target threshold calibration."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def softmax_pos_prob(logits_2d: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits_2d / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex[:, 1] / ex.sum(axis=1)


def fit_temperature_2class(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Minimize validation NLL over scalar temperature T (strictly on `val`)."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.cross_entropy(logits_t / t, labels_t)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


def fit_temperature_binary(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Minimize validation BCE over scalar temperature T for single-logit binary models."""
    lt = torch.tensor(val_logits, dtype=torch.float32)
    yt = torch.tensor(val_labels, dtype=torch.float32)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.binary_cross_entropy_with_logits(lt / t, yt)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


def calibrate_fpr_thresholds(val_probs: np.ndarray, val_labels: np.ndarray) -> Dict[str, float]:
    """Compute operating thresholds at 0.1%, 0.5%, and 1.0% FPR strictly on `val`."""
    neg = np.sort(val_probs[val_labels == 0])
    if len(neg) == 0:
        return {"fpr_0.1pct": 0.5, "fpr_0.5pct": 0.5, "fpr_1.0pct": 0.5}
    return {
        "fpr_0.1pct": float(np.quantile(neg, 0.999)),
        "fpr_0.5pct": float(np.quantile(neg, 0.995)),
        "fpr_1.0pct": float(np.quantile(neg, 0.990)),
    }


def calibrate_per_surface_thresholds(
    val_rows: list[dict],
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    global_thresholds: Dict[str, float],
    *,
    min_neg_per_surface: int = 200,
) -> Dict[str, Dict[str, float]]:
    """Compute per-HTTP-surface calibrated thresholds strictly on `val`.

    Falls back to `global_thresholds` for surfaces with fewer than `min_neg_per_surface`
    validation negatives so small slices never overfit thresholds.
    """
    by_surf: Dict[str, list[int]] = {}
    for idx, r in enumerate(val_rows):
        surf = str(r.get("surface") or "").lower()
        if surf:
            by_surf.setdefault(surf, []).append(idx)

    out: Dict[str, Dict[str, float]] = {}
    for surf, idxs in sorted(by_surf.items()):
        arr = np.array(idxs, dtype=np.int64)
        s_y = val_labels[arr]
        s_p = val_probs[arr]
        neg = np.sort(s_p[s_y == 0])
        if len(neg) < min_neg_per_surface:
            out[surf] = {k: round(float(v), 5) for k, v in global_thresholds.items()}
        else:
            out[surf] = {
                "fpr_0.1pct": round(float(np.quantile(neg, 0.999)), 5),
                "fpr_0.5pct": round(float(np.quantile(neg, 0.995)), 5),
                "fpr_1.0pct": round(float(np.quantile(neg, 0.990)), 5),
            }
    return out


def prob_to_attack_score_100(prob: float) -> int:
    """Map calibrated probability [0, 1] -> Cloudflare-style continuous risk score [0, 100]."""
    return int(round(max(0.0, min(1.0, prob)) * 100.0))
