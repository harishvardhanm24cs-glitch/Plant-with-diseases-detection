# Applied Artificial Intelligence — Machine Learning & Computer Vision

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18%20%7C%202.22-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.x-D00000?logo=keras&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189FDD)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Engineering-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-6E40C9)
![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-12.9%20%7C%20RTX%204060-76B900?logo=nvidia&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-36%20Tests%20Passing-0A9EDC?logo=pytest&logoColor=white)

A complete, leakage-safe portfolio of **Persevex AI Internship** deliverables and an advanced multi-task computer vision extension, demonstrating end-to-end **tabular machine learning**, **deep learning / transfer learning**, **multi-source dataset engineering**, **probability calibration**, **out-of-distribution (OOD) rejection**, **explainable AI (SHAP & Grad-CAM)**, **GPU-accelerated training (WSL2 RTX 4060)**, and **interactive Streamlit deployment**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Technical Skills Demonstrated](#technical-skills-demonstrated)
- [Architecture & Data-Flow Diagrams](#architecture--data-flow-diagrams)
- [Key Visualizations](#key-visualizations)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Repository Safety & Publication Notes](#repository-safety--publication-notes)
- [Project Status & Limitations](#project-status--limitations)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

| Project | Role | Objective | Core Algorithms | Dataset(s) | Verified Headline Results | Documentation |
|---|---|---|---|---|---|---|
| **1. ConnectTel Customer Churn** | Original Internship Deliverable | Predict telecom churn & quantify retention drivers | Logistic Regression, Random Forest, **XGBoost**, GridSearchCV, SHAP | Telco Customer Churn (`7,043` rows, `21` cols) | **ROC-AUC `84.77%`**, Recall **`75.40%`**, F1 `63.66%` (`thr=0.3190`), `5/5` tests | [`customer-churn/README.md`](customer-churn/README.md) |
| **2. PlantHealth AI V1** | Original Internship Deliverable | Classify 38 plant leaf disease/healthy classes | Custom CNN, **ResNet50** (2-stage transfer learning) | PlantVillage (`54,305` images, `14` crops, `38` classes) | Custom CNN **`95.52%`**, ResNet50 **`98.33%`**, `11/11` tests | [`plant-disease/README.md`](plant-disease/README.md) |
| **3. PlantHealth AI V2** | Advanced Engineering Extension | Generalize across 40 crops + real-world photos with calibration & OOD rejection | Multi-Task **EfficientNetB0** (`4.73M` params), Masked Loss, Temp Scaling, Grad-CAM | PlantVillage + PlantDoc + 30-Species (`72,592` valid images) | Species **`91.94%`** (`0.8316` F1), Disease **`94.67%`**, Accepted **`98.11%`** (`88.05%` cov), `20/20` tests | [`plant-disease-v2/README.md`](plant-disease-v2/README.md) |

---

## Technical Skills Demonstrated

- **Leakage-Safe Data Engineering**: Exact SHA-256 and perceptual dHash deduplication before splitting, stratified split manifests, zero cross-split overlap (`train`/`val`/`test`/`protected_*`), and fold-only preprocessing (`ColumnTransformer`, `scale_pos_weight`, training-only augmentation).
- **Multi-Task Deep Learning**: Shared-backbone `EfficientNetB0` with independent species (`40`) and disease (`21`) heads, supervised-count masked cross-entropy loss (`0.0` gradient leakage from species-only images), and `CompatibilityResolver` preventing impossible `(species, disease)` diagnoses.
- **Calibration & Open-Set Safety**: Post-hoc temperature scaling (`T_species = 1.3056`, `T_disease = 1.3498` cutting ECE by 57–65%), energy/margin/confidence rejection tuned strictly on validation + OOD calibration splits, and explicit species-only abstention.
- **Explainable AI (XAI)**: `TreeExplainer` SHAP beeswarm/bar/waterfall plots for tabular churn and dual-head Grad-CAM attention maps for plant species and disease.
- **Reproducibility & QA**: `36` automated `pytest` tests (including `AppTest` UI checks, fresh-process model reload, and SHA-256 artifact manifests) and cross-OS parity (WSL2 RTX 4060 training + native Windows CPU inference).

---

## Architecture & Data-Flow Diagrams

### 1. ConnectTel Customer Churn Pipeline
```mermaid
flowchart LR
    A["Telco CSV (7,043 x 21)"] --> B["Clean TotalCharges & Drop customerID"]
    B --> C["Stratified 80/20 Split (5,634 / 1,409)"]
    C --> D["Feature Engineering (TotalChargesPerTenure, ServiceCount, TenureGroup)"]
    D --> E["ColumnTransformer (Scaler + OneHotEncoder)"]
    E --> F["5-Fold Stratified GridSearchCV (LR, RF, XGBoost)"]
    F --> G["OOF Threshold Tuning (0.3190) -> XGBoost (AUC 0.8477)"]
    G --> H["SHAP TreeExplainer & Retention Insights"]
```

### 2. PlantHealth AI V1 Training & Inference Pipeline
```mermaid
flowchart LR
    A["PlantVillage (54,305 images, 38 classes)"] --> B["dHash Dedup & 70/15/15 Split"]
    B --> C["Custom CNN ([0,1] norm) -> 95.52% Test Acc"]
    B --> D["ResNet50 (preprocess_input, 2-Stage) -> 98.33% Test Acc"]
    D --> E["Export plantdiseasemodel.h5 + class_names.json"]
    E --> F["Streamlit V1 App (app.py)"]
```

### 3. PlantHealth AI V2 Multi-Task Architecture
```mermaid
flowchart TD
    I["224x224 RGB Input (EfficientNet Preprocess)"] --> BB["EfficientNetB0 Backbone (Stage 2: block6a+ Unfrozen, BN Frozen)"]
    BB --> GAP["GlobalAveragePooling2D + BatchNorm + Dropout(0.30)"]
    GAP --> SH["Species Head: Dense(256) + Dropout -> Softmax(40)"]
    GAP --> DH["Disease Head: Dense(256) + Dropout -> Softmax(21)"]
    SH --> TS["Temp Scaling (T=1.3056) & Rejection (conf>=0.70, margin>=0.15)"]
    DH --> TD["Temp Scaling (T=1.3498) & CompatibilityResolver"]
```

---

## Key Visualizations

| ConnectTel SHAP Summary (`XGBoost`) | PlantHealth V1 ResNet50 Confusion Matrix |
| :---: | :---: |
| ![ConnectTel SHAP Beeswarm](customer-churn/reports/figures/10_shap_beeswarm.png) | ![PlantHealth V1 Confusion Matrix](plant-disease/reports/07_resnet50_confusion_matrix.png) |

| PlantHealth V2 Per-Source Comparison | PlantHealth V2 Calibration Reliability |
| :---: | :---: |
| ![V2 Per-Source Comparison](plant-disease-v2/reports/v2_per_source_comparison.png) | ![V2 Reliability Diagrams](plant-disease-v2/reports/v2_reliability_diagrams.png) |

---

## Repository Structure

```text
intern-project/
├── AGENTS.md
├── PROJECT_PLAN.md
├── README.md
├── .gitignore
├── docs/
│   ├── REQUIREMENTS_TRACEABILITY.md    # Persevex PDF compliance (CH-01..18, CV-01..21)
│   ├── DECISIONS.md / PROGRESS.md    # V1 & Churn engineering logs
│   ├── FINAL_RELEASE_REPORT.md       # Original internship release audit
│   └── V2_DATASET_REGISTRY.md / V2_DECISIONS.md / V2_PROGRESS.md
├── customer-churn/
│   ├── README.md
│   ├── requirements.txt
│   ├── Customer_Churn_Prediction.ipynb
│   ├── src/                          # features.py, train_baselines.py, tune_models.py, evaluate_churn.py
│   ├── tests/                        # 5 pytest tests
│   └── reports/                      # CSV/JSON metrics & 14 figures
├── plant-disease/
│   ├── README.md
│   ├── requirements.txt
│   ├── app.py                        # V1 Streamlit app (38 PlantVillage classes)
│   ├── 01CustomCNN.ipynb & 02TransferLearning.ipynb
│   ├── class_names.json
│   ├── src/                          # data_pipeline.py, cnn_baseline.py, resnet_transfer.py, inference.py
│   ├── tests/                        # 11 pytest tests
│   └── reports/                      # Evaluation_Report.pdf, metrics, 8 figures
└── plant-disease-v2/
    ├── README.md
    ├── MODEL_CARD.md & DATASET_ATTRIBUTION.md
    ├── requirements.txt & requirements-training.txt
    ├── app.py & start_app.ps1        # V2 5-section Streamlit app
    ├── configs/v2_train_config.json
    ├── calibration_config.json & frozen_evaluation_config.json
    ├── species_classes.json, disease_classes.json, taxonomy.json, species_disease_compatibility.json
    ├── src/                          # data_pipeline.py, losses.py, calibrate.py, evaluate_final.py, inference_v2.py, explainability.py
    ├── tests/                        # 20 pytest tests
    └── reports/                      # V2_FINAL_EVALUATION_REPORT.pdf, audit/selection reports, charts, Grad-CAM
```

*(Excluded from Git tracking: `.venv/`, raw datasets, `*.h5`/`*.keras`/`*.joblib` checkpoints, `backups/`, `submission/*.zip`, and local user-supplied image folders.)*

---

## Quick Start

### 1. Clone & Create Environment
**Windows PowerShell:**
```powershell
git clone <your-repo-url>
cd intern-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / WSL2:**
```bash
git clone <your-repo-url>
cd intern-project
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Run Applications & Tests
- **ConnectTel Churn (`5` tests)**: `cd customer-churn && pip install -r requirements.txt && pytest -v`
- **PlantHealth AI V1 (`11` tests + Streamlit)**: `cd plant-disease && pip install -r requirements.txt && pytest -v && streamlit run app.py`
- **PlantHealth AI V2 (`20` tests + Streamlit on port `8502`)**:
  ```powershell
  cd plant-disease-v2
  pip install -r requirements.txt
  pytest -v
  streamlit run app.py --server.port 8502
  ```
*(Note: Trained model binaries `*.keras` / `*.h5` / `*.joblib` and raw datasets are excluded from Git via `.gitignore`; see individual project READMEs and [`plant-disease-v2/DATASET_ATTRIBUTION.md`](plant-disease-v2/DATASET_ATTRIBUTION.md) to obtain or reconstruct them.)*

---

## Repository Safety & Publication Notes
- Raw datasets (`customer-churn/data/`, `plant-disease/data/`, `plant-disease-v2/data/`, and the 30 local user-supplied species folders) and large model weights (`*.h5`, `*.keras`, `*.joblib`) must **not** be pushed to public GitHub repositories.
- The user-supplied 30-species dataset (`15,715` images) has unspecified redistribution rights; V2 is classified for **local research and controlled demonstration use only**.
- No open-source license file is assumed or added without explicit repository owner authorization.

---

## Project Status & Limitations
- **ConnectTel Customer Churn**: `READY_FOR_SUBMISSION` (`CH-01..CH-18` complete). Observational SHAP associations are not causal; not a live CRM integration.
- **PlantHealth AI V1**: `READY_FOR_SUBMISSION` (`CV-01..CV-21` complete). Restricted to 14 PlantVillage crops under lab-style lighting.
- **PlantHealth AI V2**: `PROMOTION_APPROVED_WITH_LIMITATIONS` / `READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS`. Expands coverage to 40 crops with calibrated confidence and `87.5%` OOD rejection (`720` corrected OOD test images), but **26 crops are species-only**, **seed disease diagnosis is unsupported**, and **unknown flowering plants (`flower_tulips`) show `69.5%` rejection**.

---

## Acknowledgements
- **Internship Provider**: **Persevex** (original 7-page project specification dated 13 November 2026).
- **Datasets & Models**: Telco Customer Churn (`blastchar`), PlantVillage (`CC0 1.0`), PlantDoc (`CC-BY-4.0`), TensorFlow Flowers (`CC-BY-2.0`), Imagenette, Wikimedia Commons contributors, and Keras/TensorFlow ImageNet pretrained weights.
- **Libraries**: Python, TensorFlow, Keras, Scikit-learn, XGBoost, SHAP, Streamlit, Pandas, NumPy, Matplotlib, SciPy, Pytest.
