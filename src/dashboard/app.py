from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import streamlit as st

from src.config import load_config
from src.feedback.store import FeedbackStore
from src.monitoring.drift import compute_psi


st.set_page_config(page_title="Dynamic Risk Assessment", layout="wide")
st.title("Self-Learning Predictive Analytics — Dynamic Risk Assessment")

cfg = load_config("configs/credit_default.yaml")
db_path = os.getenv("DB_PATH", "data/risk_system.db")
store = FeedbackStore(db_path)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Model History")
    history = store.get_model_history()
    if history.empty:
        st.info("No model promotion/rollback events recorded yet.")
    else:
        st.dataframe(history, use_container_width=True)

with col2:
    st.subheader("Confirmed Feedback & Risk Trends")
    feedback = store.get_joined_feedback()
    if feedback.empty:
        st.info("No joined prediction-outcome records yet.")
    else:
        st.metric("Confirmed Outcomes", len(feedback))
        st.bar_chart(feedback["risk_band"].value_counts())

st.subheader("Feature Drift (PSI)")
data_files = sorted(Path("data").glob("*.csv"))
if data_files:
    df = pd.read_csv(data_files[0])
    mid = len(df) // 2
    psi_rows = []
    for col in cfg["features"]["numeric"]:
        psi_val = compute_psi(df[col].iloc[:mid].values, df[col].iloc[mid:].values)
        psi_rows.append({"feature": col, "psi": round(psi_val, 4)})
    st.dataframe(pd.DataFrame(psi_rows), use_container_width=True)
else:
    st.info("No CSV dataset found in data/ yet. Run scripts/demo_drift.py to generate synthetic data.")
