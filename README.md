# Self-Learning Predictive Analytics System for Dynamic Risk Assessment

Production-style prototype for dynamic credit default risk assessment with online learning, drift detection, champion/challenger promotion, and human-in-the-loop governance.

## Architecture
- **Domain Config (`configs/credit_default.yaml`)**: Centralizes target, timestamps, features, protected attributes, risk bands, drift thresholds, and retraining triggers so the domain can be swapped (e.g., fraud, health, insurance).
- **Data & Validation (`src/data/`)**: Loads CSVs from `data/` or generates time-stamped synthetic credit data with class imbalance, delayed labels, rejected-applicant selection bias, and injectable concept drift. Enforces schema, missing-value, and range checks, and uses chronological splitting only.
- **Features & Models (`src/features/`, `src/models/`)**: Shared `ColumnTransformer` excluding protected attributes; inverse propensity weighting (IPW) for reject-inference bias; Logistic Regression baseline, LightGBM, and River online learner; MLflow tracking; PR-AUC, ROC-AUC, Brier score, ECE, recall at fixed FPR, and group fairness reporting.
- **Scoring API (`src/api/app.py`)**: FastAPI `/score` endpoint returning probability, risk band (`low`/`medium`/`high`), top 5 SHAP reasons, and model version, logging every prediction to SQLite.
- **Feedback & Drift (`src/feedback/`, `src/monitoring/`)**: SQLite store joining predictions to delayed confirmed outcomes; PSI for feature/score drift and ADWIN on prediction errors.
- **Retraining & Promotion (`src/retraining/`)**: Drift/performance-triggered retraining, champion/challenger evaluation on a later time window, human-approval gate, and rollback support.
- **Dashboard (`src/dashboard/app.py`)**: Streamlit UI for risk trends, drift, feedback, and model history.

## Setup & Usage
```bash
pip install -e ".[dev]"
pytest -v
python scripts/demo_drift.py
```

Or run the full stack with Docker Compose:
```bash
docker compose up --build
```
- Scoring API: `http://localhost:8000/docs`
- Dashboard: `http://localhost:8501`

## Limitations
- When no CSV is provided in `data/`, the system uses synthetic data. **Results on synthetic data are not real-world evidence.**
- Reject inference uses inverse propensity weighting (IPW) on observed approvals, which assumes no unmeasured confounders in the approval policy.
