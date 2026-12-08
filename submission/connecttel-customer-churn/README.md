# ConnectTel — Customer Churn Prediction (`COMPLETE`)

End-to-end tabular ML pipeline predicting telecom customer churn on the authentic Telco Customer Churn dataset (`7,043` rows × `21` columns), with leakage-safe preprocessing, hypothesis testing, 5-fold Stratified CV + `GridSearchCV`, SHAP interpretability, and retention recommendations.

## Technology Stack
- Python `3.11.9`, `pandas==2.3.3`, `numpy==2.1.3`, `scipy==1.17.1`, `scikit-learn==1.6.1`, `xgboost==2.1.4`, `shap==0.47.2`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `jupyter==1.1.1`, `pytest==9.2.0` (pinned in `requirements.txt`).

## Dataset Source
- **Kaggle**: `blastchar/telco-customer-churn` (https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Expected local path**: `customer-churn/data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`).

## Installation & Execution
```bash
cd customer-churn
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python -m src.train_baselines
python -m src.tune_models
python -m src.evaluate_churn
jupyter nbconvert --to notebook --execute --inplace Customer_Churn_Prediction.ipynb
```

## Measured Results
- **5-Fold Stratified CV (`N = 5,634` train split)**:
  - `XGBoost` *(Selected)*: `ROC-AUC = 0.8494 ± 0.0117`
  - `RandomForest`: `ROC-AUC = 0.8476 ± 0.0105`
  - `LogisticRegression`: `ROC-AUC = 0.8460 ± 0.0112`
- **Held-Out Test Set (`N = 1,409`, untouched during training/tuning)**:
  - `XGBoost (thr=0.3190, OOF-selected)`: `ROC-AUC = 0.8477`, `Accuracy = 0.7715`, `Precision = 0.5508`, `Recall = 0.7540`, `F1 = 0.6366` (`TN=805, FP=230, FN=92, TP=282`)
  - `XGBoost (thr=0.50)`: `ROC-AUC = 0.8477`, `Accuracy = 0.8048`, `Precision = 0.6787`, `Recall = 0.5027`, `F1 = 0.5776`
- **Top SHAP Drivers (XGBoost, Positive Class)**: `Contract_Month-to-month` (`0.6141`), `tenure` (`0.3749`), `OnlineSecurity_No` (`0.2218`), `InternetService_Fiber optic` (`0.1864`), `TechSupport_No` (`0.1797`).
- **Tests**: `pytest -v` → `5 passed` (including fresh-process reload of `models/selected_churn_model.joblib`).

## Known Limitations
- Observational dataset: hypothesis tests and SHAP measure statistical/model associations, not causal intervention lift.
- Outputs are uncalibrated churn scores for ranking/triage rather than calibrated risk probabilities.
