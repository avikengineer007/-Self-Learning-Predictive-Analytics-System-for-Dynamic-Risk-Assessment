from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def generate_synthetic_credit_data(
    n_samples: int = 3000,
    start_date: str = "2024-01-01",
    days_span: int = 360,
    drift_day: int | None = 210,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic time-stamped credit default records with delayed labels,
    rejected-applicant selection bias, class imbalance, and optional concept drift.

    NOTE: Synthetic data is for prototype validation only and is NOT real-world evidence.
    """
    rng = np.random.default_rng(seed)
    start_dt = datetime.fromisoformat(start_date)

    day_offsets = np.sort(rng.integers(0, days_span, size=n_samples))
    app_dates = [start_dt + timedelta(days=int(d)) for d in day_offsets]

    annual_income = rng.lognormal(mean=10.8, sigma=0.5, size=n_samples).clip(15000, 350000)
    loan_amount = (annual_income * rng.uniform(0.1, 0.6, size=n_samples)).clip(1000, 100000)
    credit_score = rng.normal(loc=680, scale=65, size=n_samples).clip(300, 850)
    debt_to_income = rng.beta(a=2.0, b=5.0, size=n_samples) * 0.8
    utilization_rate = rng.beta(a=2.2, b=3.5, size=n_samples)
    months_employed = rng.integers(0, 240, size=n_samples)
    num_open_accounts = rng.integers(1, 20, size=n_samples)
    num_delinquencies_2y = rng.poisson(lam=0.35, size=n_samples).clip(0, 10)

    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.45, 0.40, 0.15])
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "auto", "small_business"],
        size=n_samples,
        p=[0.50, 0.20, 0.20, 0.10],
    )
    age_group = rng.choice(["18-29", "30-44", "45-59", "60+"], size=n_samples, p=[0.25, 0.38, 0.25, 0.12])
    gender = rng.choice(["F", "M", "NB"], size=n_samples, p=[0.48, 0.49, 0.03])

    # Inject concept drift after drift_day
    if drift_day is not None:
        drift_mask = day_offsets >= drift_day
        debt_to_income[drift_mask] = np.clip(debt_to_income[drift_mask] + 0.15, 0.0, 1.0)
        utilization_rate[drift_mask] = np.clip(utilization_rate[drift_mask] + 0.20, 0.0, 1.0)
        credit_score[drift_mask] = np.clip(credit_score[drift_mask] - 30.0, 300, 850)
    else:
        drift_mask = np.zeros(n_samples, dtype=bool)

    # Approval decision (selection bias: low credit score / high DTI more likely rejected)
    approval_logit = 2.2 + 0.012 * (credit_score - 620) - 2.5 * debt_to_income - 0.4 * num_delinquencies_2y
    approval_prob = 1.0 / (1.0 + np.exp(-approval_logit))
    approved = (rng.uniform(0, 1, size=n_samples) < approval_prob).astype(int)

    # True default probability (only observed for approved borrowers)
    default_logit = (
        -2.4
        - 0.012 * (credit_score - 660)
        + 2.2 * debt_to_income
        + 1.6 * utilization_rate
        + 0.45 * num_delinquencies_2y
        - 0.004 * months_employed
        + 0.8 * drift_mask.astype(float)
    )
    default_prob = 1.0 / (1.0 + np.exp(-default_logit))
    raw_default = (rng.uniform(0, 1, size=n_samples) < default_prob).astype(float)

    # Rejected applicants have no observed outcome (NaN)
    default_12m = np.where(approved == 1, raw_default, np.nan)

    # Delayed outcome dates (30 to 90 days after application for approved)
    outcome_delays = rng.integers(30, 91, size=n_samples)
    outcome_dates = [
        (app_dates[i] + timedelta(days=int(outcome_delays[i]))).strftime("%Y-%m-%d")
        if approved[i] == 1
        else None
        for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "application_id": [f"APP-{i:06d}" for i in range(n_samples)],
            "application_date": [d.strftime("%Y-%m-%d") for d in app_dates],
            "outcome_date": outcome_dates,
            "approved": approved,
            "annual_income": np.round(annual_income, 2),
            "loan_amount": np.round(loan_amount, 2),
            "credit_score": np.round(credit_score, 0),
            "debt_to_income": np.round(debt_to_income, 4),
            "utilization_rate": np.round(utilization_rate, 4),
            "months_employed": months_employed,
            "num_open_accounts": num_open_accounts,
            "num_delinquencies_2y": num_delinquencies_2y,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "age_group": age_group,
            "gender": gender,
            "default_12m": default_12m,
        }
    )
    return df
