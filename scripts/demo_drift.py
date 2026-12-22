from __future__ import annotations

import json
from pathlib import Path
from src.config import load_config
from src.data.generator import generate_synthetic_credit_data
from src.data.ingestion import time_split
from src.feedback.store import FeedbackStore
from src.models.train import train_models
from src.monitoring.drift import AdwinErrorMonitor, compute_psi
from src.retraining.pipeline import should_retrain, train_challenger_and_evaluate


def main() -> None:
    print("=== Dynamic Risk Assessment: Drift & Retraining Demo ===")
    print("NOTE: Using synthetic data. Results are NOT real-world evidence.\n")

    cfg = load_config("configs/credit_default.yaml")
    df = generate_synthetic_credit_data(n_samples=2000, drift_day=200, seed=42)
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/synthetic_credit_default.csv", index=False)

    # Chronological split: pre-drift train/val, post-drift recent/eval
    train_df, val_df, post_df = time_split(df, cfg["domain"]["timestamp_column"], 0.5, 0.2)
    retrain_df, eval_df, _ = time_split(post_df, cfg["domain"]["timestamp_column"], 0.5, 0.5)

    # 1. Train initial champion
    res = train_models(train_df, val_df, cfg, model_dir="models", experiment_name="demo_drift")
    print(f"Initial Champion (v1.0.0) Val PR-AUC: {res['lgbm']['pr_auc']:.4f}")

    # 2. Detect drift (PSI on features + ADWIN on errors)
    psi_scores = {
        col: compute_psi(train_df[col].values, retrain_df[col].values)
        for col in cfg["features"]["numeric"]
    }
    adwin = AdwinErrorMonitor(delta=cfg["drift"]["adwin_delta"])
    for _, row in retrain_df[retrain_df["default_12m"].notna()].iterrows():
        adwin.update(int(row["default_12m"]), 0.15)

    trigger, reason = should_retrain(psi_scores, adwin.drift_detected, res["lgbm"]["pr_auc"], cfg)
    print(f"Drift Check -> Trigger={trigger} | Reason: {reason}")

    # 3. Train challenger & evaluate on later window
    if trigger:
        comp = train_challenger_and_evaluate(
            train_df=retrain_df,
            eval_df=eval_df,
            champion_path="models/champion.joblib",
            config=cfg,
            model_dir="models",
            new_version="v1.1.0",
        )
        print("\n=== Champion vs Challenger (Later Window) ===")
        print(json.dumps(comp, indent=2))
        verdict = "PROMOTE (pending human approval)" if comp["challenger_wins"] else "KEEP CHAMPION"
        print(f"\nRecommendation: {verdict}")

    store = FeedbackStore("data/risk_system.db")
    store.log_model_event("v1.0.0", "INITIAL_DEPLOY", res["lgbm"], approved_by="system")


if __name__ == "__main__":
    main()
