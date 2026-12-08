# ConnectTel — Customer Churn Prediction

Predictive machine learning pipeline built for the **Persevex AI Internship** (`CH-01`–`CH-18`) to identify telecom customers at risk of churning and surface actionable retention drivers with SHAP.

---

## Problem Statement

Telecommunication providers face high customer acquisition costs and need to identify subscribers likely to churn early enough to target retention offers effectively—without relying on uncalibrated accuracy on imbalanced data.

---

## What the Project Does

- Cleans and audits the Telco Customer Churn dataset (`11` blank `TotalCharges` entries at `tenure == 0` imputed to `0.0`; `customerID` excluded from predictors).
- Performs training-only (`N = 5,634`) univariate, bivariate, and multivariate EDA with 12+ annotated figures.
- Conducts statistical hypothesis tests:
  - **Fiber Optic vs. DSL**: Chi-square test ($p = 2.02 \times 10^{-61}$, OR $= 3.162$, Cramér's $V = 0.2487$).
  - **Partner vs. No Partner**: Chi-square test ($p = 1.06 \times 10^{-27}$, OR $= 0.510$, Cramér's $V = 0.1453$).
- Engineers three domain features (`TotalChargesPerTenure`, `ServiceCount`, `TenureGroup`) inside a leakage-safe `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`).
- Tunes **Logistic Regression**, **Random Forest**, and **XGBoost** using 5-fold stratified `GridSearchCV` (`scoring="roc_auc"`) with fold-level class-imbalance weighting (`class_weight="balanced"` / `scale_pos_weight`).
- Optimizes the decision threshold (`0.3190`) on out-of-fold predictions and explains global/local drivers via `shap.TreeExplainer`.

---

## Dataset

- **Source**: Authentic Telco Customer Churn (`7,043` customer records, `21` original columns).
- **Split**: Stratified `80/20` holdout (`5,634` training / `1,409` held-out test), keeping `test` untouched until model and threshold selection were finalized.
- **Class Balance**: Imbalanced churn target handled strictly within training folds.

---

## Verified Model Performance (Held-Out Test, `N = 1,409`)

| Metric | Result |
|---|---|
| **Selected Model** | **XGBoost** (`thr = 0.3190`) |
| **ROC-AUC** | **84.77%** (`0.8477`) |
| **Accuracy** | **77.15%** (`0.7715`) |
| **Precision** | **55.08%** (`0.5508`) |
| **Recall** | **75.40%** (`0.7540`) |
| **F1-score** | **63.66%** (`0.6366`) |
| **Decision Threshold** | `0.3190` (OOF-tuned) |
| **Automated Tests** | **5 passed** (`pytest -v`) |

- **Why Recall, Precision & ROC-AUC Matter**: Missing a churning customer (false negative) forfeits recurring revenue, while contacting a non-churner (false positive) incurs a smaller incentive cost. Lowering the threshold from `0.50` to `0.3190` lifts recall from `50.27%` to `75.40%` while preserving `84.77%` ranking discrimination (`ROC-AUC`).

---

## Explainable AI & Visualizations

`shap.TreeExplainer` identifies contract type (month-to-month), tenure, internet service (fiber optic), and monthly/total charges as primary model drivers.

| Held-Out ROC Curves | Test Confusion Matrices | SHAP Beeswarm (`XGBoost`) |
| :---: | :---: | :---: |
| ![ROC Curves](reports/figures/08_test_roc_curves.png) | ![Confusion Matrices](reports/figures/09_test_confusion_matrices.png) | ![SHAP Beeswarm](reports/figures/10_shap_beeswarm.png) |

---

## What the Project Does Not Do

- Does **not** predict customer churn with absolute certainty.
- Does **not** establish causal relationships from observational statistical associations or SHAP values.
- Does **not** automatically contact customers or execute retention campaigns.
- Does **not** guarantee revenue or retention ROI improvements.
- Does **not** integrate with live telecom billing/CRM systems.

---

## Installation & Execution

```powershell
cd customer-churn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
jupyter nbconvert --to notebook --execute Customer_Churn_Prediction.ipynb
```
*(Place the Kaggle Telco Churn CSV in `customer-churn/data/` before retraining from scratch.)*
