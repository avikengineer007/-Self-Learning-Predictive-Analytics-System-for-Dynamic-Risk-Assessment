from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import load_config
from src.feedback.store import FeedbackStore


class ScoreRequest(BaseModel):
    application_id: str
    annual_income: float
    loan_amount: float
    credit_score: float
    debt_to_income: float
    utilization_rate: float
    months_employed: int
    num_open_accounts: int
    num_delinquencies_2y: int
    home_ownership: str
    loan_purpose: str


class ReasonItem(BaseModel):
    feature: str
    impact: float


class ScoreResponse(BaseModel):
    application_id: str
    probability: float
    risk_band: str
    top_reasons: list[ReasonItem]
    model_version: str


def assign_risk_band(prob: float, config: dict[str, Any]) -> str:
    bands = config["risk_bands"]
    if prob < bands["low_max"]:
        return "low"
    if prob < bands["medium_max"]:
        return "medium"
    return "high"


def create_app(
    config_path: str = "configs/credit_default.yaml",
    model_path: str | None = None,
    db_path: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Dynamic Risk Assessment API", version="0.1.0")
    cfg = load_config(config_path)
    m_path = Path(model_path or os.getenv("MODEL_PATH", "models/champion.joblib"))
    store = FeedbackStore(db_path or os.getenv("DB_PATH", "data/risk_system.db"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_exists": str(m_path.exists())}

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        if not m_path.exists():
            raise HTTPException(status_code=503, detail="Champion model not found")

        bundle = joblib.load(m_path)
        preprocessor = bundle["preprocessor"]
        model = bundle["model"]
        feature_cols = bundle["feature_cols"]
        model_version = bundle["version"]

        payload = req.model_dump()
        row_df = pd.DataFrame([{c: payload[c] for c in feature_cols}])
        X = preprocessor.transform(row_df)
        prob = float(model.predict_proba(X)[0, 1])
        risk_band = assign_risk_band(prob, cfg)

        # Top 5 SHAP reasons
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X)
            if isinstance(shap_vals, list):
                sv = np.asarray(shap_vals[1][0], dtype=float)
            else:
                sv = np.asarray(shap_vals[0], dtype=float)
            feat_names = preprocessor.get_feature_names_out()
        except Exception:
            sv = np.asarray(X[0], dtype=float)
            feat_names = [f"f_{i}" for i in range(len(sv))]

        top_idx = np.argsort(np.abs(sv))[::-1][:5]
        top_reasons = [
            ReasonItem(feature=str(feat_names[i]), impact=round(float(sv[i]), 4))
            for i in top_idx
        ]

        store.log_prediction(
            application_id=req.application_id,
            features={c: payload[c] for c in feature_cols},
            probability=prob,
            risk_band=risk_band,
            model_version=model_version,
        )

        return ScoreResponse(
            application_id=req.application_id,
            probability=round(prob, 6),
            risk_band=risk_band,
            top_reasons=top_reasons,
            model_version=model_version,
        )

    return app


app = create_app()
