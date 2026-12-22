from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_feature_columns(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols), excluding protected attributes."""
    protected = set(config["features"].get("protected_attributes", []))
    num_cols = [c for c in config["features"]["numeric"] if c not in protected]
    cat_cols = [c for c in config["features"]["categorical"] if c not in protected]
    return num_cols, cat_cols


def build_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    """Build shared sklearn ColumnTransformer for training and serving."""
    num_cols, cat_cols = get_feature_columns(config)
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def compute_reject_inference_weights(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> np.ndarray:
    """Compute inverse propensity weights (IPW) for approved applicants to account
    for selection bias from rejected applicants having no observed outcome.
    """
    decision_col = config["domain"].get("decision_column", "approved")
    if decision_col not in df.columns:
        return np.ones(len(df), dtype=float)

    num_cols, cat_cols = get_feature_columns(config)
    feature_cols = num_cols + cat_cols
    pre = build_preprocessor(config)
    X_all = pre.fit_transform(df[feature_cols])
    y_app = df[decision_col].astype(int).values

    if len(np.unique(y_app)) < 2:
        return np.ones(len(df), dtype=float)

    prop_model = LogisticRegression(max_iter=500, random_state=42)
    prop_model.fit(X_all, y_app)
    p_app = prop_model.predict_proba(X_all)[:, 1]
    weights = 1.0 / np.clip(p_app, 0.1, 1.0)
    return weights
