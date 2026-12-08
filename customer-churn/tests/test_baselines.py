"""Tests for ConnectTel Phase 2 baseline pipelines and artifact reloading."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def test_saved_baseline_pipelines_reload_and_predict():
    root = Path(__file__).resolve().parents[1]
    lr_path = root / "models" / "baseline_logisticregression.joblib"
    rf_path = root / "models" / "baseline_randomforest.joblib"
    assert lr_path.exists() and lr_path.stat().st_size > 0
    assert rf_path.exists() and rf_path.stat().st_size > 0

    lr_pipe = joblib.load(lr_path)
    rf_pipe = joblib.load(rf_path)

    sample = pd.DataFrame(
        [
            {
                "SeniorCitizen": 0,
                "tenure": 3,
                "MonthlyCharges": 85.0,
                "TotalCharges": 255.0,
                "TotalChargesPerTenure": 85.0,
                "ServiceCount": 3,
                "gender": "Female",
                "Partner": "No",
                "Dependents": "No",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "UnseenMethod",
                "TenureGroup": "0-12m",
            }
        ]
    )

    for pipe in (lr_pipe, rf_pipe):
        probs = pipe.predict_proba(sample)
        assert probs.shape == (1, 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.isclose(probs.sum(axis=1), 1.0).all()
