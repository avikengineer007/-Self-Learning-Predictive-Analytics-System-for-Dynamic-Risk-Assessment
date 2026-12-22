from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from river import compose, linear_model, preprocessing
from sklearn.linear_model import LogisticRegression

from src.features.pipeline import (
    build_preprocessor,
    compute_reject_inference_weights,
    get_feature_columns,
)
from src.models.evaluation import evaluate_predictions, fairness_report


def train_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: dict[str, Any],
    model_dir: str | Path = "models",
    experiment_name: str = "credit_default_risk",
) -> dict[str, Any]:
    """Train Logistic Regression, LightGBM, and River online learner on confirmed outcomes.
    Logs metrics to MLflow and saves the best batch model + online learner.
    """
    target_col = config["domain"]["target_column"]
    fixed_fpr = config["evaluation"]["fixed_fpr"]
    protected_attrs = config["features"]["protected_attributes"]
    num_cols, cat_cols = get_feature_columns(config)
    feature_cols = num_cols + cat_cols

    # Learn only from confirmed outcomes (non-null target)
    train_conf = train_df[train_df[target_col].notna()].copy()
    val_conf = val_df[val_df[target_col].notna()].copy()

    weights_all = compute_reject_inference_weights(train_df, config)
    train_weights = weights_all[train_df[target_col].notna().values]

    preprocessor = build_preprocessor(config)
    X_train = preprocessor.fit_transform(train_conf[feature_cols])
    y_train = train_conf[target_col].astype(int).values
    X_val = preprocessor.transform(val_conf[feature_cols])
    y_val = val_conf[target_col].astype(int).values

    # 1. Logistic Regression baseline
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train, sample_weight=train_weights)
    lr_probs = lr.predict_proba(X_val)[:, 1]
    lr_metrics = evaluate_predictions(y_val, lr_probs, fixed_fpr=fixed_fpr)

    # 2. LightGBM
    lgbm = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train, sample_weight=train_weights)
    lgbm_probs = lgbm.predict_proba(X_val)[:, 1]
    lgbm_metrics = evaluate_predictions(y_val, lgbm_probs, fixed_fpr=fixed_fpr)

    # 3. River online learner (numeric features)
    online_model = compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(),
    )
    for _, row in train_conf.iterrows():
        x_dict = {c: float(row[c]) for c in num_cols}
        online_model.learn_one(x_dict, int(row[target_col]))

    online_probs = np.array(
        [
            online_model.predict_proba_one({c: float(row[c]) for c in num_cols}).get(True, 0.5)
            for _, row in val_conf.iterrows()
        ]
    )
    online_metrics = evaluate_predictions(y_val, online_probs, fixed_fpr=fixed_fpr)

    # Fairness report on LightGBM
    fairness = fairness_report(
        y_val,
        lgbm_probs,
        val_conf.reset_index(drop=True),
        protected_attrs,
        threshold=config["risk_bands"]["medium_max"],
    )

    # Log to MLflow if available
    if mlflow is not None and hasattr(mlflow, "start_run"):
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="phase3_training"):
            for prefix, m in [("lr", lr_metrics), ("lgbm", lgbm_metrics), ("online", online_metrics)]:
                for k, v in m.items():
                    mlflow.log_metric(f"{prefix}_{k}", v)

    # Save artifacts
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": "v1.0.0",
        "model_type": "lgbm",
        "preprocessor": preprocessor,
        "model": lgbm,
        "baseline_lr": lr,
        "online_model": online_model,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "metrics": lgbm_metrics,
        "fairness": fairness,
    }
    joblib.dump(bundle, out_dir / "champion.joblib")

    return {
        "lr": lr_metrics,
        "lgbm": lgbm_metrics,
        "online": online_metrics,
        "fairness": fairness,
        "artifact_path": str(out_dir / "champion.joblib"),
    }
