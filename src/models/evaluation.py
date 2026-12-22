from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def recall_at_fixed_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.05) -> float:
    """Compute recall (TPR) at a fixed false-positive rate."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= target_fpr
    if not valid.any():
        return 0.0
    return float(np.max(tpr[valid]))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fixed_fpr: float = 0.05,
) -> dict[str, float]:
    """Compute all required classification & calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "recall_at_fixed_fpr": recall_at_fixed_fpr(y_true, y_prob, target_fpr=fixed_fpr),
    }


def fairness_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    df: pd.DataFrame,
    protected_attrs: list[str],
    threshold: float = 0.30,
) -> dict[str, dict[str, dict[str, float]]]:
    """Report selection rate, TPR, and FPR across protected attribute groups."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    report: dict[str, dict[str, dict[str, float]]] = {}

    for attr in protected_attrs:
        if attr not in df.columns:
            continue
        report[attr] = {}
        for group_val, idx in df.groupby(attr).groups.items():
            pos = np.array(list(idx))
            yt = y_true[pos]
            yp = y_pred[pos]
            sel_rate = float(np.mean(yp)) if len(yp) > 0 else 0.0
            tpr = float(np.mean(yp[yt == 1])) if (yt == 1).any() else 0.0
            fpr = float(np.mean(yp[yt == 0])) if (yt == 0).any() else 0.0
            report[attr][str(group_val)] = {
                "count": int(len(pos)),
                "positive_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
            }
    return report
