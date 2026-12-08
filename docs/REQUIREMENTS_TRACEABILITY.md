# Requirements Traceability Matrix

Source of truth: `selected-internship-projects-internship-projects-2026-11-13.pdf` (7 pages; provided in conversation artifact store, not copied into `docs/source/`).
Statuses: `NOT_STARTED`, `IN_PROGRESS`, `PASS`, `FAIL`, `BLOCKED`, `OPTIONAL_DEFERRED`.

## ConnectTel — Customer Churn Prediction (PDF pp. 2–4)

| ID | Requirement / Acceptance Evidence | PDF Pages | Status | Artifact Path | Evidence / Command / Date |
|---|---|---|---|---|---|
| CH-01 | Actual Telco dataset source and schema | 2 | PASS | `customer-churn/Customer_Churn_Prediction.ipynb` | Kaggle `blastchar/telco-customer-churn`, 7,043x21, SHA256 `88be4b...` (2026-12-07) |
| CH-02 | Missing/invalid values handled with before/after counts | 4 | PASS | `customer-churn/src/features.py` | 11 blank `TotalCharges` (`tenure==0`) -> `0.0`; 0 remaining NaN; `pytest` 5/5 (2026-12-07) |
| CH-03 | Univariate and multivariate analysis | 4 | PASS | `customer-churn/Customer_Churn_Prediction.ipynb` | Training-only ($N=5,634$) univariate, bivariate & multivariate EDA executed (2026-12-07) |
| CH-04 | Annotated feature/target plots | 2–3 | PASS | `customer-churn/reports/figures/01_*.png`–`12_*.png` | 12 figures saved & rendered inline (2026-12-07) |
| CH-05 | Fiber vs DSL and partner vs no-partner hypothesis tests | 2 | PASS | `customer-churn/Customer_Churn_Prediction.ipynb` | H1 Fiber vs DSL ($p=2.02\times10^{-61}$, OR=3.162, $V=0.2487$); H2 Partner ($p=1.06\times10^{-27}$, OR=0.510, $V=0.1453$) (2026-12-07) |
| CH-06 | At least 3 engineered features; named examples plus third | 2, 4 | PASS | `customer-churn/src/features.py` | `TotalChargesPerTenure`, `ServiceCount`, `TenureGroup`; `pytest` 5/5 (2026-12-07) |
| CH-07 | One-hot encoding and numeric scaling | 2–3 | PASS | `customer-churn/src/features.py` | `ColumnTransformer` (`SimpleImputer`+`StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`); `(5634, 51)` (2026-12-07) |
| CH-08 | Trained Logistic Regression | 3 | PASS | `customer-churn/reports/test_evaluation_results.csv` | Tuned CV AUC `0.8460`, Held-out Test AUC `0.8417` (2026-12-07) |
| CH-09 | Trained Random Forest | 3 | PASS | `customer-churn/reports/test_evaluation_results.csv` | Tuned CV AUC `0.8476`, Held-out Test AUC `0.8436` (2026-12-07) |
| CH-10 | Trained XGBoost (chosen) | 3–4 | PASS | `customer-churn/models/selected_churn_model.joblib` | Tuned CV AUC `0.8494`, Held-out Test AUC `0.8477`; fresh-process reload `5/5` `pytest` (2026-12-07) |
| CH-11 | Documented class imbalance handling | 2–3 | PASS | `customer-churn/src/tune_models.py` | Fold-level `class_weight="balanced"` / `scale_pos_weight` + OOF threshold `0.3190` (2026-12-07) |
| CH-12 | Stratified K-fold CV results | 3–4 | PASS | `customer-churn/reports/tuned_cv_results.csv` | Shared 5-fold `StratifiedKFold(seed=42)` across LR, RF & XGBoost (2026-12-07) |
| CH-13 | GridSearchCV best parameters/results | 3–4 | PASS | `customer-churn/reports/model_selection_metadata.json` | LR (8), RF (12), XGBoost (16) candidates via `GridSearchCV(scoring="roc_auc")` (2026-12-07) |
| CH-14 | ROC-AUC-based comparison and ROC curves | 3–4 | PASS | `customer-churn/reports/figures/08_test_roc_curves.png` | Held-out ROC comparison across all 3 models (`0.8477` XGBoost) (2026-12-07) |
| CH-15 | Precision/recall and confusion matrix heatmap | 3 | PASS | `customer-churn/reports/figures/09_test_confusion_matrices.png` | Held-out CM (`TN=805, FP=230, FN=92, TP=282`, `Recall=0.7540`, `F1=0.6366`) (2026-12-07) |
| CH-16 | SHAP summary plots and driver interpretation | 3–4 | PASS | `customer-churn/reports/figures/10_shap_beeswarm.png` | `TreeExplainer` beeswarm, bar, local waterfall; additivity verified (2026-12-07) |
| CH-17 | Actual findings and retention recommendations at notebook end | 3–4 | PASS | `customer-churn/Customer_Churn_Prediction.ipynb` | Section 11 business insights, recommendations & limitations (2026-12-07) |
| CH-18 | Executed comprehensive professional notebook | 3–4 | PASS | `customer-churn/Customer_Churn_Prediction.ipynb` | Executed end-to-end via `nbconvert --execute` (`1.17 MB`, exit `0`) (2026-12-07) |

*Note: No numerical churn performance threshold is specified in the PDF.*

## PlantHealth AI — Plant Disease Classification (PDF pp. 5–7)

| ID | Requirement / Acceptance Evidence | PDF Pages | Status | Artifact Path | Evidence / Command / Date |
|---|---|---|---|---|---|
| CV-01 | Authentic PlantVillage source and counts | 5 | PASS | `plant-disease/splits/audit_summary.json` | Kaggle `abdallahalidev/plantvillage-dataset` (`color/`), 54,305 images, 0 corrupted (2026-12-07) |
| CV-02 | All 38 class mapping | 5, 7 | PASS | `plant-disease/class_names.json` | Sorted 38-class list verified in both notebooks & `inference.py` (2026-12-07) |
| CV-03 | Disjoint train/validation/test manifests | 7 | PASS | `plant-disease/splits/{train,val,test}.csv` | 38,015 / 8,145 / 8,145 (70/15/15%), 0 SHA-256 & 0 dHash overlap (2026-12-07) |
| CV-04 | Standard 224x224 chosen image input | 5 | PASS | `plant-disease/src/data_pipeline.py` | Verified `(4, 224, 224, 3)` batch shape in notebooks & tests (2026-12-07) |
| CV-05 | Correct normalization/model preprocessing | 5 | PASS | `plant-disease/src/inference.py` | Custom CNN `[0,1]` vs ResNet50 `preprocess_input`; auto-detected in `inference.py`; `pytest` 10/10 (2026-12-07) |
| CV-06 | Training rotations, zoom, flips | 5 | PASS | `plant-disease/src/data_pipeline.py` | `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)` (2026-12-07) |
| CV-07 | Augmentation visuals in both notebooks | 6 | PASS | `plant-disease/reports/02_*.png`, `03_*.png` | Generated & rendered inline in `01CustomCNN.ipynb` & `02TransferLearning.ipynb` (2026-12-07) |
| CV-08 | Scratch CNN with requested layer types | 5, 7 | PASS | `plant-disease/models/custom_cnn_best.keras` | Genuine trained checkpoint (`41.42 MB`); `test_accuracy=0.9552`, `macro_f1=0.9344` on `test.csv` ($N=8,145$) (2026-12-08) |
| CV-09 | Transfer learning with ResNet50 chosen | 6–7 | PASS | `plant-disease/models/resnet50_best.keras` | ImageNet-pretrained ResNet50; `test_accuracy=0.9833`, `macro_f1=0.9807` on `test.csv` ($N=8,145$) (2026-12-08) |
| CV-10 | Freeze then fine-tune with validation selection | 6–7 | PASS | `plant-disease/reports/resnet50_summary.json` | Stage 1 (8 ep) `val_acc=0.9686` -> Stage 2 (12 ep, BN frozen) `val_acc=0.9837`, `val_loss=0.0452` (2026-12-08) |
| CV-11 | EarlyStopping callbacks | 6 | PASS | `plant-disease/src/train_resnet50.py` | `EarlyStopping(monitor="val_loss", restore_best_weights=True)` active; Custom CNN restored Epoch 9 (`0.9556`), ResNet50 Stage 2 (`0.9837`) (2026-12-08) |
| CV-12 | Best ModelCheckpoint | 6 | PASS | `plant-disease/models/resnet50_best.keras` | `ModelCheckpoint(save_best_only=True)` saved `custom_cnn_best.keras` (`a0b63a6f...`) & `resnet50_best.keras` (`aa853ede...`) (2026-12-08) |
| CV-13 | Dropout and Batch Normalization | 6 | PASS | `plant-disease/src/resnet_transfer.py` | Verified in both Custom CNN and ResNet50 heads; base BN frozen during Stage 2 fine-tuning (2026-12-08) |
| CV-14 | Accuracy, per-class precision/recall/F1 and support | 6 | PASS | `plant-disease/reports/*_classification_report.csv` | Full 38-class precision/recall/F1/support + macro/weighted averages for both models (2026-12-08) |
| CV-15 | Training and validation curves in both notebooks | 6 | PASS | `plant-disease/reports/04_custom_cnn_history.png`, `05_resnet50_history.png` | Custom CNN 13-epoch (`custom_cnn_history.json`) & ResNet50 20-epoch curves generated & embedded in both notebooks (2026-12-08) |
| CV-16 | Confusion matrices | 6–7 | PASS | `plant-disease/reports/06_custom_cnn_confusion_matrix.png`, `07_*.png` | 38-class heatmaps generated for both Custom CNN and ResNet50 on `test.csv` (2026-12-08) |
| CV-17 | Reloadable `plantdiseasemodel.h5` | 6 | PASS | `plant-disease/models/plantdiseasemodel.h5` | `92.44 MB` exported; fresh-process reload `RELOAD_OK (None, 38) 0.0` (2026-12-08) |
| CV-18 | 10 seeded random test images, actual/predicted | 7 | PASS | `plant-disease/reports/08_10_random_test_predictions.png` | 10 seeded (`SEED=42`, unfiltered) test predictions (`10/10` correct, `0.9816`–`1.0000` conf) (2026-12-08) |
| CV-19 | Both executed named notebooks | 6 | PASS | `plant-disease/01CustomCNN.ipynb`, `02TransferLearning.ipynb` | Both executed cleanly with final metrics & plots (2026-12-08) |
| CV-20 | Separate evaluation report | 6–7 | PASS | `plant-disease/reports/Evaluation_Report.pdf` | 15-section PDF generated from measured test metrics & figures (2026-12-08) |
| CV-21 | Streamlit `app.py` (optional deliverable, Week 4 task) | 6–7 | PASS | `plant-disease/app.py` | Verified with real `plantdiseasemodel.h5` on held-out test images (`3/3` correct, `1.0` conf) + `AppTest` (2026-12-08) |

### Separate Accuracy Target Checks (PDF p. 7)

| ID | Target | Status | Measured Value | Evidence / Date |
|---|---|---|---|---|
| CV-TGT-01 | Custom CNN baseline accuracy > 70% | **PASS** | **`0.9552` (`95.52%`)** on `test.csv` ($N=8,145$) | `final_evaluation_summary.json` (2026-12-08) |
| CV-TGT-02 | Transfer learning (ResNet50) accuracy > 90% | **PASS** | **`0.9833` (`98.33%`)** on `test.csv` ($N=8,145$) | `final_evaluation_summary.json` & `Evaluation_Report.pdf` (2026-12-08) |
