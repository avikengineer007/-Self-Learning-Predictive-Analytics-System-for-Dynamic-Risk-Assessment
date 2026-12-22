from pathlib import Path
import numpy as np

from src.feedback.store import FeedbackStore
from src.monitoring.drift import AdwinErrorMonitor, compute_psi


def test_feedback_store_join(tmp_path: Path):
    store = FeedbackStore(tmp_path / "test.db")
    store.log_prediction(
        application_id="APP-1",
        features={"credit_score": 700},
        probability=0.12,
        risk_band="medium",
        model_version="v1.0.0",
    )
    store.log_outcome(application_id="APP-1", default_12m=0, outcome_date="2025-01-15", approved=1)
    joined = store.get_joined_feedback()
    assert len(joined) == 1
    assert joined.iloc[0]["default_12m"] == 0


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(1.5, 1.0, size=1000)
    assert compute_psi(base, same) < 0.10
    assert compute_psi(base, shifted) > 0.25


def test_adwin_error_monitor():
    monitor = AdwinErrorMonitor(delta=0.01)
    for _ in range(100):
        monitor.update(0, 0.05)
    for _ in range(100):
        monitor.update(1, 0.05)
    assert monitor.drift_detected is True
