from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from lightgbm import LGBMClassifier

from src.features.pipeline import (
    build_preprocessor,
    compute_reject_inference_weights,
    get_feature_columns,
)
from src.feedback.store import FeedbackStore
from src.models.evaluation import evaluate_predictions


def should_retrain(
    psi_scores: dict[str, float],
    adwin_drift: bool,
    current_pr_auc: float | None,
    config: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether retraining is triggered by drift or performance drop."""
    psi_crit = config["drift"]["psi_critical"]
    min_pr_auc = config["evaluation"]["min_pr_auc"]

    max_psi = max(psi_scores.values()) if psi_scores else 0.0
    if max_psi >= psi_crit:
        return True, f"PSI critical threshold exceeded ({max_psi:.3f} >= {psi_crit})"
    if adwin_drift:
        return True, "ADWIN detected error drift"
    if current_pr_auc is not None and current_pr_auc < min_pr_auc:
        return True, f"PR-AUC dropped below minimum ({current_pr_auc:.3f} < {min_pr_auc})"
    return False, "No trigger fired"


def train_challenger_and_evaluate(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    champion_path: str | Path,
    config: dict[str, Any],
    model_dir: str | Path = "models",
    new_version: str = "v1.1.0",
) -> dict[str, Any]:
    """Train a challenger on confirmed outcomes and compare against champion on a later window."""
    target_col = config["domain"]["target_column"]
    fixed_fpr = config["evaluation"]["fixed_fpr"]
    promo_metric = config["retraining"]["promotion_metric"]
    num_cols, cat_cols = get_feature_columns(config)
    feature_cols = num_cols + cat_cols

    train_conf = train_df[train_df[target_col].notna()].copy()
    eval_conf = eval_df[eval_df[target_col].notna()].copy()

    weights_all = compute_reject_inference_weights(train_df, config)
    train_weights = weights_all[train_df[target_col].notna().values]

    preprocessor = build_preprocessor(config)
    X_train = preprocessor.fit_transform(train_conf[feature_cols])
    y_train = train_conf[target_col].astype(int).values

    challenger = LGBMClassifier(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    challenger.fit(X_train, y_train, sample_weight=train_weights)

    X_eval_chal = preprocessor.transform(eval_conf[feature_cols])
    y_eval = eval_conf[target_col].astype(int).values
    chal_probs = challenger.predict_proba(X_eval_chal)[:, 1]
    chal_metrics = evaluate_predictions(y_eval, chal_probs, fixed_fpr=fixed_fpr)

    champ_bundle = joblib.load(champion_path)
    X_eval_champ = champ_bundle["preprocessor"].transform(eval_conf[feature_cols])
    champ_probs = champ_bundle["model"].predict_proba(X_eval_champ)[:, 1]
    champ_metrics = evaluate_predictions(y_eval, champ_probs, fixed_fpr=fixed_fpr)

    challenger_wins = chal_metrics[promo_metric] > champ_metrics[promo_metric]

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chal_bundle = {
        "version": new_version,
        "model_type": "lgbm",
        "preprocessor": preprocessor,
        "model": challenger,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "metrics": chal_metrics,
    }
    joblib.dump(chal_bundle, out_dir / "challenger.joblib")

    return {
        "champion_version": champ_bundle["version"],
        "challenger_version": new_version,
        "champion_metrics": champ_metrics,
        "challenger_metrics": chal_metrics,
        "promotion_metric": promo_metric,
        "challenger_wins": bool(challenger_wins),
    }


def promote_challenger(
    model_dir: str | Path,
    approved_by: str,
    store: FeedbackStore | None = None,
) -> str:
    """Promote challenger.joblib to champion.joblib after human approval, keeping backup for rollback."""
    if not approved_by or not approved_by.strip():
        raise ValueError("Human approval (approved_by) is required for promotion")

    m_dir = Path(model_dir)
    champ_path = m_dir / "champion.joblib"
    chal_path = m_dir / "challenger.joblib"
    prev_path = m_dir / "champion_prev.joblib"

    if not chal_path.exists():
        raise FileNotFoundError("No challenger.joblib found to promote")
    if champ_path.exists():
        shutil.copy2(champ_path, prev_path)
    shutil.copy2(chal_path, champ_path)

    bundle = joblib.load(champ_path)
    if store is not None:
        store.log_model_event(
            model_version=bundle["version"],
            action="PROMOTE",
            metrics=bundle.get("metrics", {}),
            approved_by=approved_by,
        )
    return bundle["version"]


def rollback_champion(
    model_dir: str | Path,
    approved_by: str,
    store: FeedbackStore | None = None,
) -> str:
    """Rollback champion.joblib to champion_prev.joblib."""
    m_dir = Path(model_dir)
    champ_path = m_dir / "champion.joblib"
    prev_path = m_dir / "champion_prev.joblib"
    if not prev_path.exists():
        raise FileNotFoundError("No champion_prev.joblib found for rollback")
    shutil.copy2(prev_path, champ_path)
    bundle = joblib.load(champ_path)
    if store is not None:
        store.log_model_event(
            model_version=bundle["version"],
            action="ROLLBACK",
            metrics=bundle.get("metrics", {}),
            approved_by=approved_by,
        )
    return bundle["version"]
