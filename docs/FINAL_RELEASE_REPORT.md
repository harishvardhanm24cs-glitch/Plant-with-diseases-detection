# Final Release & Submission Readiness Report

**Release Date**: 2026-12-08  
**Final Submission Classification**: **`READY_FOR_SUBMISSION`**  
*(Source of truth: `selected-internship-projects-internship-projects-2026-11-13.pdf`, pp. 1–7, audited via conversation artifact store; `docs/source/` is empty.)*

---

## 1. Final Project Status

| Project | Status | Primary Deliverables |
|---|---|---|
| **1. ConnectTel — Customer Churn Prediction** | **`COMPLETE`** | `Customer_Churn_Prediction.ipynb`, `models/selected_churn_model.joblib`, `src/`, `tests/`, `reports/`, `README.md`, `requirements.txt` |
| **2. PlantHealth AI — Plant Disease Classification** | **`COMPLETE`** | `01CustomCNN.ipynb`, `02TransferLearning.ipynb`, `models/plantdiseasemodel.h5`, `reports/Evaluation_Report.pdf`, `app.py`, `class_names.json`, `splits/`, `src/`, `tests/`, `README.md`, `requirements.txt` |

---

## 2. Actual Model Performance & Accuracy Target Assessment

### ConnectTel Customer Churn (`N = 1,409` Held-Out Test Set, `374` Churners)
- **Selected Model**: `XGBoost` (selected by 5-fold CV ROC-AUC `0.8494 ± 0.0117`; threshold `0.3190` frozen on OOF training predictions).
- **Held-Out Test Metrics**: `ROC-AUC = 0.8477`, `Recall = 0.7540`, `F1 = 0.6366`, `Precision = 0.5508`, `Accuracy = 0.7715` (`TN=805, FP=230, FN=92, TP=282`).
- **Baseline & Comparison**: `LogisticRegression` (`AUC=0.8417`), `RandomForest` (`AUC=0.8436`).

### PlantHealth AI (`splits/test.csv`, `N = 8,145`, `38` Classes)
| Model | Internship Target | Measured Held-Out Accuracy | Macro F1 | Weighted F1 | Target Met? |
|---|---|---:|---:|---:|---|
| **Custom CNN** (`custom_cnn_best.keras`) | > 70% | **95.52%** (`0.9552`) | 0.9344 | 0.9560 | **PASS** |
| **ResNet50** (`resnet50_best.keras`, Stage 2) | > 90% | **98.33%** (`0.9833`) | 0.9807 | 0.9833 | **PASS** |

- **Exported H5 Model**: `models/plantdiseasemodel.h5` (`96,934,880` bytes / `92.44 MB`, `SHA256=fd2bc6b79d7db4f7f6266537d329715b5fedefd42d1967f1453bbca5e4d79e72`), fresh-process reload verified.
- **Custom CNN History & Validation Reconciliation**: `reports/custom_cnn_history.json` (13 epochs, `274.73 min`, Epoch 9 best `val_accuracy = 0.9556`, `val_loss = 0.1352`) and `reports/04_custom_cnn_history.png` are present; independent verification of `custom_cnn_best.keras` (`SHA256=a0b63a6f...`) confirms `val.csv` `0.9556` vs `test.csv` `0.9552` ($N=8,145$).
- **10 Seeded Random Test Predictions** (`SEED=42`, unfiltered): `10/10` correct (`0.85`–`1.00` confidence).

---

## 3. Automated Test & Application Verification Results
- **ConnectTel (`customer-churn/`)**: `pytest -v` → **`5 passed in 3.25s`** (cleaning, zero-tenure handling, unseen categories, baseline & selected XGBoost fresh-process reload).
- **PlantHealth AI (`plant-disease/`)**: `pytest -v` → **`11 passed in 14.76s`** (duplicate-aware splits, preprocessing parity, augmentation, Custom CNN, ResNet50 ImageNet + BatchNorm freezing, H5 fresh-process reload, `Evaluation_Report.pdf` generation, RGB/L/RGBA & corrupted image handling, real healthy/diseased H5 inference, Streamlit `AppTest` + Reset state).
- **Notebooks**: All 3 notebooks (`Customer_Churn_Prediction.ipynb` 32 cells, `01CustomCNN.ipynb` 15 cells, `02TransferLearning.ipynb` 15 cells) have `0` error cells, `0` unexecuted code cells, and `0` obsolete `TRAINING_PENDING` outputs.
- **Live Streamlit App**: Running at `http://localhost:8501` (`/_stcore/health` → `200 ok`); real `plantdiseasemodel.h5` inference verified on held-out images (`3/3` correct, `1.0` confidence).
  - *Browser Limitation*: Automated Chrome DevTools screenshot capture was unavailable because Chrome remote debugging (`DevToolsActivePort`) is not enabled on the host. Manual verification: open `http://localhost:8501` in a browser and upload any `.JPG`/`.PNG` leaf image from `plant-disease/data/plantvillage dataset/color/`.

---

## 4. Submission ZIP Archives & Checksums

| Archive | Size | SHA-256 | Extracted Smoke Test |
|---|---:|---|---|
| `submission/ConnectTel_Customer_Churn.zip` | `2,229,734` bytes (`2.13 MB`) | `2e522d68b51cba19835446e70e63810c44636dfbb8a0569059eb33165117f388` | `ZIP_CHURN_LOAD_OK Pipeline` |
| `submission/PlantHealth_AI.zip` | `109,392,932` bytes (`104.33 MB`) | `e517faf7404451fc5cc6a3e0f1aba63a6b35dccf8e2304a8fdd5596b25c07c00` | `ZIP_PLANT_LOAD_OK (None, 38) 38` |

Both archives exclude `.venv`, raw `data/`, `__pycache__`, `.pytest_cache`, and credentials.

---

## 5. Remaining Limitations
1. `docs/source/` does not contain a local copy of the original 7-page PDF (audited from conversation artifact store).
2. PlantVillage lab-to-field domain shift and uncalibrated softmax/churn scores are disclosed in both notebooks, `Evaluation_Report.pdf`, `app.py`, and `README.md`s.
