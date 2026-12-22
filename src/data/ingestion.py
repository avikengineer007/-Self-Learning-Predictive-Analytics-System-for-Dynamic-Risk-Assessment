from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

from src.data.generator import generate_synthetic_credit_data


def validate_dataframe(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Validate schema, missing values in features, and numeric ranges."""
    domain = config["domain"]
    features = config["features"]
    required_cols = (
        [domain["id_column"], domain["timestamp_column"], domain["target_column"]]
        + features["numeric"]
        + features["categorical"]
        + features["protected_attributes"]
    )
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    feature_cols = features["numeric"] + features["categorical"]
    null_counts = df[feature_cols].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Unexpected missing values in feature columns: {cols_with_nulls}")

    # Domain range checks (credit default)
    if "credit_score" in df.columns:
        if not df["credit_score"].between(300, 850).all():
            raise ValueError("credit_score out of valid range [300, 850]")
    if "annual_income" in df.columns:
        if (df["annual_income"] <= 0).any():
            raise ValueError("annual_income must be > 0")
    if "debt_to_income" in df.columns:
        if not df["debt_to_income"].between(0.0, 2.0).all():
            raise ValueError("debt_to_income out of valid range [0, 2]")


def load_or_generate_data(
    config: dict[str, Any],
    data_dir: str | Path = "data",
    n_samples: int = 3000,
) -> tuple[pd.DataFrame, bool]:
    """Load CSV from data_dir if available, otherwise generate synthetic data.

    Returns (dataframe, is_synthetic).
    """
    data_path = Path(data_dir)
    csv_files = sorted(data_path.glob("*.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0])
        is_synthetic = "synthetic" in csv_files[0].name.lower()
    else:
        data_path.mkdir(parents=True, exist_ok=True)
        out_path = data_path / "synthetic_credit_default.csv"
        df = generate_synthetic_credit_data(n_samples=n_samples)
        df.to_csv(out_path, index=False)
        is_synthetic = True

    validate_dataframe(df, config)
    return df, is_synthetic


def time_split(
    df: pd.DataFrame,
    timestamp_col: str,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe chronologically into train, validation, and test sets."""
    sorted_df = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(sorted_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        sorted_df.iloc[:train_end].copy(),
        sorted_df.iloc[train_end:val_end].copy(),
        sorted_df.iloc[val_end:].copy(),
    )
