from pathlib import Path
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import load_config
from src.data.generator import generate_synthetic_credit_data
from src.data.ingestion import time_split
from src.models.train import train_models


def test_scoring_api_end_to_end(tmp_path: Path):
    cfg = load_config("configs/credit_default.yaml")
    df = generate_synthetic_credit_data(n_samples=400, drift_day=None, seed=9)
    train_df, val_df, _ = time_split(df, cfg["domain"]["timestamp_column"], 0.6, 0.2)

    model_dir = tmp_path / "models"
    train_models(train_df, val_df, cfg, model_dir=model_dir, experiment_name="test_api")

    db_path = tmp_path / "risk.db"
    app = create_app(
        config_path="configs/credit_default.yaml",
        model_path=str(model_dir / "champion.joblib"),
        db_path=str(db_path),
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/score",
        json={
            "application_id": "APP-TEST-001",
            "annual_income": 65000.0,
            "loan_amount": 15000.0,
            "credit_score": 690.0,
            "debt_to_income": 0.25,
            "utilization_rate": 0.35,
            "months_employed": 48,
            "num_open_accounts": 5,
            "num_delinquencies_2y": 0,
            "home_ownership": "MORTGAGE",
            "loan_purpose": "debt_consolidation",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["probability"] <= 1.0
    assert data["risk_band"] in {"low", "medium", "high"}
    assert len(data["top_reasons"]) == 5
    assert data["model_version"] == "v1.0.0"
