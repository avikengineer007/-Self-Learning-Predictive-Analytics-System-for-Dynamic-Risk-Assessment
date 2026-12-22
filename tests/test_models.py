from pathlib import Path
from src.config import load_config
from src.data.generator import generate_synthetic_credit_data
from src.data.ingestion import time_split
from src.features.pipeline import get_feature_columns
from src.models.train import train_models


def test_protected_attributes_excluded():
    cfg = load_config("configs/credit_default.yaml")
    num_cols, cat_cols = get_feature_columns(cfg)
    all_feats = set(num_cols + cat_cols)
    for attr in cfg["features"]["protected_attributes"]:
        assert attr not in all_feats


def test_train_models_end_to_end(tmp_path: Path):
    cfg = load_config("configs/credit_default.yaml")
    df = generate_synthetic_credit_data(n_samples=600, drift_day=None, seed=123)
    train_df, val_df, _ = time_split(df, cfg["domain"]["timestamp_column"], 0.6, 0.2)

    res = train_models(
        train_df,
        val_df,
        cfg,
        model_dir=tmp_path / "models",
        experiment_name="test_credit_default",
    )
    assert "lgbm" in res and "lr" in res and "online" in res
    assert 0.0 <= res["lgbm"]["pr_auc"] <= 1.0
    assert 0.0 <= res["lgbm"]["roc_auc"] <= 1.0
    assert 0.0 <= res["lgbm"]["brier_score"] <= 1.0
    assert Path(res["artifact_path"]).exists()
    assert "age_group" in res["fairness"]
