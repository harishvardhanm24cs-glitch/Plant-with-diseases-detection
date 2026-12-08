"""Unit tests for ConnectTel cleaning, feature engineering, and preprocessing."""

import numpy as np
import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_telco_data,
    engineer_features,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 55.0,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 10,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0,
                "TotalCharges": "200.0",
                "Churn": "Yes",
            },
        ]
    )


def test_clean_telco_data_handles_blank_total_charges_and_drops_id():
    cleaned, audit = clean_telco_data(_sample_df())
    assert "customerID" not in cleaned.columns
    assert cleaned["TotalCharges"].dtype.kind == "f"
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[1, "TotalCharges"] == 200.0
    assert cleaned["Churn"].tolist() == [0, 1]
    assert audit["total_charges_non_numeric_before"] == 1
    assert audit["zero_tenure_missing_total_charges"] == 1
    assert audit["remaining_missing_total_charges"] == 0


def test_engineer_features_zero_tenure_and_service_count():
    cleaned, _ = clean_telco_data(_sample_df())
    featured = engineer_features(cleaned)

    # Zero tenure falls back to MonthlyCharges without divide-by-zero
    assert featured.loc[0, "TotalChargesPerTenure"] == 55.0
    assert featured.loc[1, "TotalChargesPerTenure"] == 20.0

    # 'No internet service' must NOT be counted as an active service
    assert featured.loc[0, "ServiceCount"] == 2  # PhoneService + OnlineSecurity
    assert featured.loc[1, "ServiceCount"] == 1  # PhoneService only

    assert featured.loc[0, "TenureGroup"] == "0-12m"
    assert featured.loc[1, "TenureGroup"] == "0-12m"
    assert np.isfinite(featured["TotalChargesPerTenure"]).all()


def test_preprocessor_handles_unseen_categories_and_missing_values():
    cleaned, _ = clean_telco_data(_sample_df())
    featured = engineer_features(cleaned)
    X_train = featured[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    # Unseen category + missing numeric value at inference/test time
    X_test = X_train.iloc[[0]].copy()
    X_test.loc[X_test.index[0], "PaymentMethod"] = "Crypto transfer"
    X_test.loc[X_test.index[0], "MonthlyCharges"] = np.nan

    X_test_t = preprocessor.transform(X_test)
    assert X_test_t.shape[1] == X_train_t.shape[1]
    assert np.isfinite(X_test_t).all()
