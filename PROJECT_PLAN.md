# Persevex AI Internship — Project Execution Plan

Source: `selected-internship-projects-internship-projects-2026-11-13(3).pdf`, seven pages, exported 13 November 2026. The export lists two projects; the plan assumes both are in scope. Confirm assignment and actual calendar deadlines with the mentor if necessary. Four-week timelines are per project; concurrent execution is a suggested scheduling choice, not a stated company deadline. No code, dataset download, training or metric verification has been performed as part of this planning document.

## 1. Deliverable contract

| Project | PDF requirement | Proposed submission artifact |
|---|---|---|
| ConnectTel (pp. 2–4) | Comprehensive professional Jupyter notebook including business insight report at end | `customer-churn/Customer_Churn_Prediction.ipynb` |
| PlantHealth (pp. 5–7) | Custom CNN notebook | `plant-disease/01CustomCNN.ipynb` |
| PlantHealth | Transfer learning notebook | `plant-disease/02TransferLearning.ipynb` |
| PlantHealth | Trained H5 model | `plant-disease/models/plantdiseasemodel.h5` |
| PlantHealth | Evaluation document, classification report, confusion matrix, 10 random labeled prediction images | `plant-disease/reports/Evaluation_Report.pdf` (PDF format proposed) |
| PlantHealth | Optional Flask/Streamlit code; Week 4 includes simple interface | `plant-disease/app.py` (Streamlit proposed) |

Supporting deliverables: per-project README, tested requirements, reproducible dataset acquisition instructions, split manifests, actual metrics and figures, plant class mapping; optional churn fitted pipeline. Keep extras minimal. Submit large model separately if repository limits require it; ensure mentor can access it.

## 2. Technology decisions (proposed)

- Python, Jupyter, Pandas, NumPy, Seaborn/Matplotlib, Scikit-learn, XGBoost and SHAP for churn. XGBoost satisfies the more specific Week 3 wording.
- Python, TensorFlow/Keras, NumPy, Matplotlib, optional OpenCV, ResNet50 with ImageNet weights, and Streamlit for plant images. Separate environments if needed. Keras supports the requested H5 output; verify reload rather than assuming compatibility.
- Local CPU for tabular work; GPU preferred for full image training. Choose supported environment after hardware check. Do not spend money or claim free GPU availability.
- One repository, two independent subprojects. No database or separate API required. Demo runs locally by default; public hosting not requested.

## 3. Repository layout

```text
persevex-ai-internship/
  AGENTS.md
  PROJECT_PLAN.md
  README.md
  .gitignore
  docs/
    source/                     # Original PDF, if permitted
    REQUIREMENTS_TRACEABILITY.md
    DECISIONS.md
    PROGRESS.md
  customer-churn/
    README.md
    requirements.txt
    Customer_Churn_Prediction.ipynb
    data/                       # Local ignored raw data
    src/                        # Reusable preprocessing/evaluation, if needed
    tests/
    reports/                    # Measured metrics/figures
    models/                     # Optional saved fitted pipeline
  plant-disease/
    README.md
    requirements.txt
    01CustomCNN.ipynb
    02TransferLearning.ipynb
    app.py
    class_names.json
    data/                       # Local ignored raw images
    splits/                     # Reproducible manifests
    src/                        # Shared pipeline and inference
    tests/
    models/plantdiseasemodel.h5  # Produced by real training
    reports/Evaluation_Report.pdf
```

Paths are proposed, not existing artifacts. Required filenames are preserved. Keep generated heavy artifacts out of Git unless deliberately managed.

## 4. Phase plan and gates

| Phase | Churn work | Plant disease work | Exit evidence |
|---|---|---|---|
| 0 — Setup | Check Python, dependencies, data access, repo and requirements | Check GPU/runtime/disk, dataset access, versions | Environment commands, dependency files, dataset source records, traceability |
| Week 1 — Data | Load authentic dataset, clean, EDA, hypotheses, at least 3 features | Inspect all 38 classes, split 70/15/15 proposed, detect duplicates, resize and augment | Counts, schema, split checks, annotated plots and augmentation visualizations |
| Week 2 — Baselines | Stratified 80/20 proposed split, LR and RF, stratified 5-fold CV proposed | Scratch CNN with Conv/Pool/Flatten/Dense, regularization and callbacks | Real CV/training histories, checkpoint, baseline target assessment (>70% CNN) |
| Week 3 — Optimization | XGBoost, GridSearchCV for all three as quality default, choose by CV ROC-AUC | Frozen ResNet50 head training then fine-tune, validation-based checkpoint selection | Actual tuning table, learning curves, model selection rationale, >90% transfer target assessment |
| Week 4 — Delivery | Frozen-model held-out metrics, ROC/CM, SHAP, business insights, fresh execution | Held-out metrics per class, 10 random images, H5 export/reload, Streamlit demo, separate report | Verified notebooks, actual results, files and tests, limitations and handoff |

Do not tune using test data. Report validation targets during development and confirm on held-out data at final evaluation. Do not claim achieved targets before measuring. If compute or data access blocks training, report it and produce resume instructions rather than fabricate results.

## 5. Requirement traceability seed (all NOT_STARTED at planning time)

| ID | Acceptance evidence | PDF pages |
|---|---|---|
| CH-01 | Actual Telco dataset source and schema | 2 |
| CH-02 | Missing/invalid values handled with before/after counts | 4 |
| CH-03 | Univariate and multivariate analysis | 4 |
| CH-04 | Annotated feature/target plots | 2–3 |
| CH-05 | Fiber vs DSL and partner vs no-partner hypothesis tests | 2 |
| CH-06 | At least 3 engineered features; named examples plus third | 2, 4 |
| CH-07 | One-hot encoding and numeric scaling | 2–3 |
| CH-08 | Trained Logistic Regression | 3 |
| CH-09 | Trained Random Forest | 3 |
| CH-10 | Trained XGBoost (chosen) | 3–4 |
| CH-11 | Documented class imbalance handling | 2–3 |
| CH-12 | Stratified K-fold CV results | 3–4 |
| CH-13 | GridSearchCV best parameters/results | 3–4 |
| CH-14 | ROC-AUC-based comparison and ROC curves | 3–4 |
| CH-15 | Precision/recall and confusion matrix heatmap | 3 |
| CH-16 | SHAP summary plots and driver interpretation | 3–4 |
| CH-17 | Actual findings and retention recommendations at notebook end | 3–4 |
| CH-18 | Executed comprehensive professional notebook | 3–4 |
| CV-01 | Authentic PlantVillage source and counts | 5 |
| CV-02 | All 38 class mapping | 5, 7 |
| CV-03 | Disjoint train/validation/test manifests | 7 |
| CV-04 | Standard 224x224 chosen image input | 5 |
| CV-05 | Correct normalization/model preprocessing | 5 |
| CV-06 | Training rotations, zoom, flips | 5 |
| CV-07 | Augmentation visuals in both notebooks | 6 |
| CV-08 | Scratch CNN with requested layer types | 5, 7 |
| CV-09 | Transfer learning with ResNet50 chosen | 6–7 |
| CV-10 | Freeze then fine-tune with validation selection | 6–7 |
| CH-11 | — | — |
| CV-11 | EarlyStopping callbacks | 6 |
| CV-12 | Best ModelCheckpoint | 6 |
| CV-13 | Dropout and Batch Normalization | 6 |
| CV-14 | Accuracy, per-class precision/recall/F1 and support | 6 |
| CV-15 | Training and validation curves in both notebooks | 6 |
| CV-16 | Confusion matrices | 6–7 |
| CV-17 | Reloadable plantdiseasemodel.h5 | 6 |
| CV-18 | 10 seeded random test images, actual/predicted | 7 |
| CV-19 | Both executed named notebooks | 6 |
| CV-20 | Separate evaluation report | 6–7 |
| CV-21 | Streamlit app.py (optional deliverable, Week 4 task) | 6–7 |

Record each ID with status, actual path, command/output or figure evidence and date. Add separate accuracy-target checks (baseline >70%, transfer >90%, p.7). No numerical churn performance threshold is specified.

## 6. Devil's Advocate decision register

| Objection | Resolution/verification |
|---|---|
| Does the PDF demand a full product? | No; notebook-first churn and model-first vision. Include minimal demo for vision, no unrelated infrastructure. |
| Could high accuracy hide churn misses? | ROC-AUC primary; precision/recall, imbalance handling, confusion matrix, optional PR-AUC. |
| Could data leak through scaling or sampling? | Split first and fit transformations inside CV pipelines; validate disjoint sets. |
| Could the third feature be arbitrary or invalid? | Define and test TenureGroup or justified alternative; zero-tenure policy and service-count tests. |
| Can SHAP prove a retention intervention works? | No. Explain predictive associations and suggest testable business actions, not causal/ROI claims. |
| Could high vision accuracy be caused by duplicate images? | Deduplicate/group where feasible, audit overlap, disclose near-duplicate limits. |
| Can [0,1] normalization be applied identically to ResNet50? | No assumption; model-specific preprocessing with verified inference parity. |
| Are accuracy targets guarantees? | No; report actual results, failure analysis and target gaps. No cherry picking. |
| Does a high PlantVillage score establish real farm performance? | No; disclose controlled-image domain shift and uncertainty. |
| Does H5 existence mean the model works? | No; fresh-process reload and compare real inference against saved predictions. |
| Do they require app.py? | Optional in deliverables, listed in Week 4; include a small demo to cover both readings. |
| Are both projects due four weeks from today? | PDF lists relative weeks only; verify calendar dates and assignment scope with mentor. |

## 7. Initial agent task

Read `AGENTS.md`, `PROJECT_PLAN.md` and the original seven-page PDF. Audit existing repository without deleting or overwriting anything. Execute Phase 0 only: verify environment, establish project folders and documentation, identify exact official dataset sources/access requirements, and prepare isolated dependency files and data acquisition steps. Run relevant setup smoke checks and produce the requirement traceability matrix. Do not claim datasets downloaded or models trained unless actual evidence exists. Return status, files, commands/results, Devil's Advocate objections/resolutions, blockers and next action. After setup verification, follow phase order and acceptance gates.
