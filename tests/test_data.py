import pandas as pd
import pytest

from src.config import load_config
from src.data.generator import generate_synthetic_credit_data
from src.data.ingestion import time_split, validate_dataframe


def test_synthetic_generator_properties():
    df = generate_synthetic_credit_data(n_samples=500, drift_day=200, seed=7)
    assert len(df) == 500
    # Rejected applicants must have NaN outcome
    rejected = df[df["approved"] == 0]
    assert len(rejected) > 0
    assert rejected["default_12m"].isna().all()
    # Approved applicants must have binary outcome
    approved = df[df["approved"] == 1]
    assert set(approved["default_12m"].dropna().unique()).issubset({0.0, 1.0})


def test_validate_dataframe_catches_bad_range():
    cfg = load_config("configs/credit_default.yaml")
    df = generate_synthetic_credit_data(n_samples=50)
    df.loc[0, "credit_score"] = 999
    with pytest.raises(ValueError, match="credit_score"):
        validate_dataframe(df, cfg)


def test_time_split_is_chronological():
    df = generate_synthetic_credit_data(n_samples=100)
    train, val, test = time_split(df, "application_date", 0.6, 0.2)
    assert len(train) == 60
    assert len(val) == 20
    assert len(test) == 20
    assert train["application_date"].max() <= val["application_date"].min()
    assert val["application_date"].max() <= test["application_date"].min()
