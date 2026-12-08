# Engineering & Architectural Decisions

## DEC-001: Repository & Environment Isolation (2026-12-07)
- **Context**: Two independent projects (tabular churn vs. deep learning CV) with potentially conflicting package requirements (`scikit-learn`/`xgboost`/`shap` vs. `tensorflow` stack).
- **Decision**: Single repository (`d:\intern project`) with separate project subdirectories (`customer-churn/`, `plant-disease/`), each with its own `.venv`, pinned `requirements.txt` (via `pip freeze`), and `--sys-prefix` Jupyter kernelspec (`connecttel-churn` and `planthealth-cv`).
- **Rationale**: Prevents dependency conflicts (e.g., `numpy 2.1.3` in churn vs. `numpy 2.0.2` in TF 2.18.1) and keeps Jupyter kernels isolated inside each `.venv`.

## DEC-002: Hardware & Compute Selection — CPU vs. GPU (2026-12-07)
- **Context**: Hardware audit on 2026-12-07 verified Windows 10/11 (`Windows-10-10.0.26300-SP0`), 20 logical CPUs, 23.73 GB total RAM (~10.43 GB available), NVIDIA GeForce RTX 4060 (8188 MiB VRAM, Driver 591.44, CUDA 13.1), and ~144 GB free on `D:`.
- **Verified Finding**: Native Windows `tensorflow==2.18.1` in `plant-disease/.venv` reports `Physical devices: [PhysicalDevice(name='/physical_device:CPU:0', device_type='CPU')]` (`GPUs: []`).
- **Decision**:
  1. **ConnectTel Churn**: Run fully locally on CPU (tabular dataset ~7,043 rows; fast execution).
  2. **PlantHealth AI**: Local Windows `.venv` is suitable for data inspection, split manifest generation, preprocessing, evaluation, fresh-process H5 reload checks, and Streamlit `app.py`. For **full PlantVillage CNN & ResNet50 training** (~54k images), use either **WSL2 (Ubuntu) with CUDA GPU** (leveraging the local RTX 4060) or **free Google Colab / Kaggle GPU** rather than multi-hour native Windows CPU training.

## DEC-003: Source PDF Availability (2026-12-07)
- **Context**: `AGENTS.md` and `PROJECT_PLAN.md` reference `selected-internship-projects-internship-projects-2026-11-13(3).pdf` as the source of truth. `docs/source/` is currently empty.
- **Decision**: Preserved `docs/source/` for the original PDF when provided; proceeding strictly against the requirements captured in `PROJECT_PLAN.md` and `AGENTS.md`.

## DEC-004: Zero-Tenure & Blank `TotalCharges` Policy (2026-12-07)
- **Context**: `WA_Fn-UseC_-Telco-Customer-Churn.csv` has 11 rows where `TotalCharges` is blank whitespace (`' '`), and all 11 correspond exactly to `tenure == 0`.
- **Decision**: Coerce `TotalCharges` to numeric and set `TotalCharges = 0.0` when `tenure == 0` (0 completed billing months -> \$0 accumulated charges). Set `TotalChargesPerTenure = MonthlyCharges` when `tenure == 0` to prevent divide-by-zero. Preserve all 7,043 rows.

## DEC-005: PlantVillage Duplicate-Aware 70/15/15 Splitting (2026-12-07)
- **Context**: Auditing all 54,305 `color/` images found 21 exact SHA-256 duplicates and 31 exact 64-bit dHash near-duplicate excesses.
- **Decision**: Group images by `dhash` (which also groups exact SHA-256 duplicates) using `StratifiedGroupKFold` (`n_splits=20` taking 3 folds = 15% test; then `n_splits=17` taking 3 folds = 15% val; remaining 70% train). Verified 0 SHA-256 and 0 dHash overlap across splits.
- **Limitation**: Exact 64-bit dHash catches identical/recompressed/resized images but does not cluster images with non-zero Hamming distance (e.g., cropped/rotated variants); disclosed honestly.

## DEC-006: Phase 9A Evidence Reconciliation & Metric Audit (2026-12-08)
- **Context**: Phase 8B recorded `val_accuracy = 0.7882` while final test evaluation showed `0.9552`, and `custom_cnn_history.json` appeared missing. Additionally, `Evaluation_Report.pdf` showed ResNet50 test accuracy `0.9833` while Phase 8C docs cited `0.9843`.
- **Verified Resolution**:
  1. `custom_cnn_best.keras` (`SHA256=a0b63a6f89a93ead6b8abf03436f94e98c05533896f03ed2fe09801c6792a046`) completed 13 epochs (`274.73 min`) after Phase 8B's Epoch 2 snapshot (`0.7882`), restoring Epoch 9 (`best_val_accuracy = 0.9556`, `best_val_loss = 0.1352`). Independent evaluation confirms `val` `0.9556` vs `test` `0.9552` (`custom_cnn_history.json` and `04_custom_cnn_history.png` are present on disk).
  2. Reconciled ResNet50 metrics to the persisted `final_evaluation_summary.json`, `resnet50_classification_report.csv`, `resnet50_summary.json`, and `Evaluation_Report.pdf`: Stage 1 `val_acc=0.9686`, Stage 2 `val_acc=0.9837` (`491.44 min`), held-out test accuracy `0.9833` (`macro_f1=0.9807`, `weighted_f1=0.9833`).
