from pathlib import Path
from src.config import load_config
from src.data.generator import generate_synthetic_credit_data
from src.data.ingestion import time_split
from src.feedback.store import FeedbackStore
from src.models.train import train_models
from src.retraining.pipeline import (
    promote_challenger,
    rollback_champion,
    should_retrain,
    train_challenger_and_evaluate,
)


def test_retraining_promotion_and_rollback(tmp_path: Path):
    cfg = load_config("configs/credit_default.yaml")
    trigger, reason = should_retrain({"credit_score": 0.30}, False, 0.50, cfg)
    assert trigger is True
    assert "PSI" in reason

    df = generate_synthetic_credit_data(n_samples=600, drift_day=180, seed=55)
    train_df, val_df, test_df = time_split(df, cfg["domain"]["timestamp_column"], 0.5, 0.25)

    model_dir = tmp_path / "models"
    train_models(train_df, val_df, cfg, model_dir=model_dir, experiment_name="test_retrain")

    comp = train_challenger_and_evaluate(
        train_df=val_df,
        eval_df=test_df,
        champion_path=model_dir / "champion.joblib",
        config=cfg,
        model_dir=model_dir,
        new_version="v1.1.0",
    )
    assert comp["challenger_version"] == "v1.1.0"
    assert "pr_auc" in comp["challenger_metrics"]

    store = FeedbackStore(tmp_path / "risk.db")
    promoted_ver = promote_challenger(model_dir, approved_by="senior_ml_eng", store=store)
    assert promoted_ver == "v1.1.0"

    rolled_ver = rollback_champion(model_dir, approved_by="senior_ml_eng", store=store)
    assert rolled_ver == "v1.0.0"
    history = store.get_model_history()
    assert list(history["action"]) == ["ROLLBACK", "PROMOTE"]
