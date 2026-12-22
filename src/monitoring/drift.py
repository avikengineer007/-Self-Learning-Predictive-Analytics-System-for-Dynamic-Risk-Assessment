from __future__ import annotations

import numpy as np
from river.drift import ADWIN


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between expected and actual distributions."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / len(expected), 1e-6, None)
    act_pct = np.clip(act_counts / len(actual), 1e-6, None)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


class AdwinErrorMonitor:
    """ADWIN drift detector on prediction absolute errors."""

    def __init__(self, delta: float = 0.002) -> None:
        self.adwin = ADWIN(delta=delta)
        self.drift_detected = False
        self.n_updates = 0

    def update(self, y_true: int, y_prob: float) -> bool:
        error = abs(float(y_true) - float(y_prob))
        self.adwin.update(error)
        self.n_updates += 1
        if self.adwin.drift_detected:
            self.drift_detected = True
        return self.adwin.drift_detected
