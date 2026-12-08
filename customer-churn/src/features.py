"""Leakage-safe data cleaning, feature engineering, and preprocessing for ConnectTel churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ACTIVE_SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalChargesPerTenure",
    "ServiceCount",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureGroup",
]


def clean_telco_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw Telco dataframe and return (cleaned_df, audit_stats).

    Policy:
    - Coerce TotalCharges to numeric (invalid/blank strings become NaN).
    - For rows with tenure == 0 and missing TotalCharges, set TotalCharges = 0.0
      (0 completed billing months -> $0 accumulated charges).
    - Drop customerID from predictors.
    - Map Churn ('Yes' -> 1, 'No' -> 0) if present.
    """
    out = df.copy()
    raw_rows = len(out)
    exact_dups = int(out.duplicated().sum())

    total_charges_num = pd.to_numeric(out["TotalCharges"], errors="coerce")
    blank_or_invalid_before = int(total_charges_num.isna().sum())
    zero_tenure_count = int((out["tenure"] == 0).sum())
    zero_tenure_missing_tc = int(((out["tenure"] == 0) & total_charges_num.isna()).sum())

    out["TotalCharges"] = total_charges_num
    zero_mask = (out["tenure"] == 0) & out["TotalCharges"].isna()
    out.loc[zero_mask, "TotalCharges"] = 0.0
    remaining_missing_tc = int(out["TotalCharges"].isna().sum())

    if "customerID" in out.columns:
        out = out.drop(columns=["customerID"])

    if "Churn" in out.columns and out["Churn"].dtype == object:
        out["Churn"] = out["Churn"].map({"No": 0, "Yes": 1})

    audit = {
        "raw_rows": raw_rows,
        "exact_duplicates": exact_dups,
        "total_charges_non_numeric_before": blank_or_invalid_before,
        "zero_tenure_rows": zero_tenure_count,
        "zero_tenure_missing_total_charges": zero_tenure_missing_tc,
        "remaining_missing_total_charges": remaining_missing_tc,
    }
    return out, audit


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, leakage-free engineered features.

    Features:
    - TotalChargesPerTenure: TotalCharges / tenure when tenure > 0; MonthlyCharges when tenure == 0.
    - ServiceCount: count of active services (strictly == 'Yes'; ignores 'No internet service' / 'No phone service').
    - TenureGroup: tenure lifecycle bucket ('0-12m', '13-24m', '25-48m', '49-72m', or 'Unknown').
    """
    out = df.copy()
    tenure = pd.to_numeric(out["tenure"], errors="coerce")
    total_charges = pd.to_numeric(out["TotalCharges"], errors="coerce")
    monthly_charges = pd.to_numeric(out["MonthlyCharges"], errors="coerce")

    out["TotalChargesPerTenure"] = np.where(
        tenure > 0,
        total_charges / tenure,
        monthly_charges,
    )

    service_matrix = out[ACTIVE_SERVICE_COLUMNS].eq("Yes")
    out["ServiceCount"] = service_matrix.sum(axis=1).astype(int)

    bins = [-0.001, 12, 24, 48, np.inf]
    labels = ["0-12m", "13-24m", "25-48m", "49-72m"]
    tenure_group = pd.cut(tenure, bins=bins, labels=labels, include_lowest=True)
    out["TenureGroup"] = tenure_group.astype(object).fillna("Unknown")

    return out


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer (fit only inside training folds)."""
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )
