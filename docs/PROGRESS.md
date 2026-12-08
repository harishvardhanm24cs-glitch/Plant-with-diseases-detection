# Project Progress Log

## Phase 0 — Environment & Project Initialization (2026-12-07)
- **Status**: `PHASE_0_COMPLETE`

## Phase 1 — Data Acquisition, Preprocessing & EDA (2026-12-07)
- **Status**: `PHASE_1_COMPLETE`

## Phase 2 — Baseline Model Implementation & Training (2026-12-07)
- **ConnectTel**: `PASS`
- **PlantHealth AI**: `IMPLEMENTATION_COMPLETE — TRAINING_PENDING`

## Phase 3 — Advanced Model Development & Optimization (2026-12-07)
- **ConnectTel**: `PASS` (`XGBoost` selected, `0.8494 ± 0.0117` CV ROC-AUC, OOF threshold `0.3190`)
- **PlantHealth AI**: `IMPLEMENTATION_COMPLETE — TRAINING_PENDING`

## Phase 4 — Final Model Evaluation & Explainable AI (2026-12-07)
- **ConnectTel**: `COMPLETE` (`CH-01`–`CH-18` all `PASS`; held-out `XGBoost` `ROC-AUC=0.8477`, `Recall=0.7540`, `F1=0.6366`)
- **PlantHealth AI**: `IMPLEMENTATION_COMPLETE — TRAINING_PENDING`

## Phase 5 — Model Export, Inference Pipeline & Streamlit Demo (2026-12-07)
- **ConnectTel**: `COMPLETE` (`5/5` tests passed, fresh-process reload verified)
- **PlantHealth AI**: `IMPLEMENTATION_COMPLETE — TRAINING_PENDING` (`app.py`, `inference.py`, `10/10` tests passed, Streamlit `/_stcore/health` `200 ok`)

## Phase 6 — Final Documentation & Submission Package (2026-12-07)
- **ConnectTel (`submission/connecttel-customer-churn/`)**: **`COMPLETE`**
  - Verified `Customer_Churn_Prediction.ipynb`, `README.md`, `requirements.txt`, `src/`, `tests/`, `reports/`, and `models/selected_churn_model.joblib` (excludes `.venv`, raw `data/`, caches, and secrets).
- **PlantHealth AI (`submission/planthealth-ai/`)**: **`IMPLEMENTATION_COMPLETE — TRAINING_PENDING`**
  - Upgraded `src/evaluate_models.py` PDF generator to cover all 15 required sections.
  - Finalized root `README.md`, `customer-churn/README.md`, and `plant-disease/README.md`.
  - Packaged `01CustomCNN.ipynb`, `02TransferLearning.ipynb`, `app.py`, `class_names.json`, `README.md`, `requirements.txt`, `pytest.ini`, `splits/`, `src/`, `tests/`, and `reports/` (excludes `.venv`, raw 54k-image `data/`, caches, and secrets).
  - **Outstanding Gap**: `models/plantdiseasemodel.h5` and `reports/Evaluation_Report.pdf` require running `src.train_cnn`, `src.train_resnet50`, and `src.evaluate_models` on a GPU runtime (WSL2 CUDA or Colab/Kaggle GPU).

## Phase 8B — Custom CNN Post-Training Verification (2026-12-07)
- **Checkpoint Verified**: `models/custom_cnn_best.keras` (`41.42 MB`, `3,611,910` params, output `(None, 38)`).
- **Validation Performance (`splits/val.csv`, $N=8,145$, test set untouched)**:
  - `val_accuracy = 0.7882` (**78.82%**, exceeds `>70%` baseline target on validation data)
  - `val_loss = 0.7126` (evaluated in `76.3s` on CPU)
- **Missing History Artifact Disclosed**: `reports/custom_cnn_history.json` and `reports/04_custom_cnn_history.png` were not present on disk (not fabricated); `CSVLogger` added to `src/train_resnet50.py` so Stage 1/Stage 2 epoch logs are persisted after every epoch.
- **Readiness**: Custom CNN baseline checkpoint is ready; **ResNet50 transfer learning (`python -m src.train_resnet50`) is the next action**, followed by `python -m src.evaluate_models`.

## Phase 8C & Final Evaluation — ResNet50 Training, Held-Out Evaluation & H5 Delivery (2026-12-08)
- **ResNet50 Two-Stage Training (`src.train_resnet50`, `491.44 min` on CPU)**:
  - Stage 1 (8 epochs, frozen ImageNet base): `val_accuracy = 0.9686`, `val_loss = 0.0902`.
  - Stage 2 (12 epochs, `conv5_block1_out+` unfrozen, BatchNorm frozen, `Adam(1e-5)`): `val_accuracy = 0.9837`, `val_loss = 0.0452`.
  - Saved `models/resnet50_best.keras`, `reports/05_resnet50_history.png`, `reports/resnet50_history.json`, `reports/resnet50_summary.json`.
- **Held-Out Test Evaluation (`src.evaluate_models` on `splits/test.csv`, $N = 8,145$)**:
  - **Custom CNN**: `accuracy = 0.9552` (`95.52%`, exceeds `>70%` target), `macro_f1 = 0.9344`, `weighted_f1 = 0.9560`.
  - **ResNet50**: `accuracy = 0.9833` (`98.33%`, exceeds `>90%` target), `macro_f1 = 0.9807`, `weighted_f1 = 0.9833`.
  - **Exported H5**: `models/plantdiseasemodel.h5` (`92.44 MB`), fresh-process reload `RELOAD_OK (None, 38) 0.0`.
  - **Generated Artifacts**: `reports/Evaluation_Report.pdf`, 38-class classification reports, confusion matrices, and 10 seeded random test predictions (`10/10` correct).
  - **Real H5 Inference Verified**: `load_plant_artifacts` + `predict_plant_disease` verified on held-out test images (`3/3` correct).
- **Overall Project Status**: **`COMPLETE`** (both ConnectTel Customer Churn and PlantHealth AI).

## Phase 9A — Final Evidence Recovery & Release Correction (2026-12-08)
- Recovered and verified `reports/custom_cnn_history.json` (13 epochs, `274.73 min`, Epoch 9 best `val_accuracy=0.9556`, `val_loss=0.1352`) and `reports/04_custom_cnn_history.png`.
- Reconciled `78.82%` (Epoch 2 mid-run snapshot) vs `95.52%` test accuracy via independent evaluation of `custom_cnn_best.keras` (`SHA256=a0b63a6f...`) on `val.csv` (`0.9556`, $N=8,145$) and `test.csv` (`0.9552`, $N=8,145$).
- Reconciled ResNet50 metrics across all docs to match `final_evaluation_summary.json` and `Evaluation_Report.pdf` (`0.9833` test accuracy, `0.9807` macro F1).
- Re-executed `01CustomCNN.ipynb` to embed `custom_cnn_summary.json` and `04_custom_cnn_history.png`, rebuilt submission ZIPs, and re-ran both `pytest` suites.

## Phase 9B — Professional UI/UX Polish & Final Release Verification (2026-12-08)
- Redesigned `plant-disease/app.py` and added `plant-disease/.streamlit/config.toml` (`#174D35` primary, `#397653` accent, `#F5F7F4` background, white cards, 2-column layout, Analyze Leaf + Reset controls, confidence progress bar, clear empty/loading/error/prediction states).
- Verified `plantdiseasemodel.h5` (`SHA256=fd2bc6b7...`) matches `resnet50_best.keras` (`SHA256=aa853ede...`) with `0.0` max abs prediction diff across 20 held-out test images (`20/20` argmax match).
- Re-executed both `01CustomCNN.ipynb` and `02TransferLearning.ipynb` (`15` cells, `0` errors, `2` PNG outputs each, `0.9833` reconciled, `dHash` near-duplicate limitation documented).
- Ran both test suites: ConnectTel `5 passed in 3.25s`; PlantHealth AI `11 passed in 14.76s`.
- Rebuilt `submission/PlantHealth_AI.zip` (`109,392,932` bytes, `SHA256=e517faf7...`) with `ZIP_PLANT_LOAD_OK (None, 38) 38`, preserving `ConnectTel_Customer_Churn.zip` untouched.
