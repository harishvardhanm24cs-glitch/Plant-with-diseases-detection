# PlantHealth AI V2 — Progress Log

## Phase 10A — V1 Backup & Root Cause Analysis (2026-12-08)
- **Status**: `PHASE_10A_COMPLETE`
- **V1 Preservation & Isolation**:
  - Backed up verified V1 implementation (code, notebooks, models, reports, splits, `app.py`, `.streamlit/`) to `backups/plant-disease-v1-20261208/`.
  - Recorded baseline SHA-256 checksums for all V1 models and submission ZIPs in `plant-disease-v2/reports/v1_checksums_baseline.json`.
  - Created isolated V2 workspace `plant-disease-v2/` (`src/`, `data/`, `models/`, `reports/`, `splits/`, `tests/`).
  - Left `plant-disease/`, `customer-churn/`, and `submission/*.zip` completely untouched.
- **New User-Provided Plant Folders Audit (`plant-disease-v2/reports/user_plant_folders_audit.json`)**:
  - Discovered **30** species folders in `d:\intern project\` totaling **15,715** images (`.jpg`: 15,631, `.jpeg`: 77, `.png`: 4, `.webp`: 3), with no disease-level subdirectories (species-only supervision).
  - **4** folders overlap PlantVillage species (`Cherry`, `jagung` -> `Corn (maize)`, `soyabean` -> `Soybean`, `tomato` -> `Tomato`); **26** folders are new species absent from V1.
- **Root Cause Audit (`plant-disease-v2/reports/phase10a_root_cause_audit.json`)**:
  - Verified V1 has **no** preprocessing, channel-order, or class-index bug (`v1_resnet50_preprocess_max_diff = 0.0`, `output_shape = [null, 38]`).
  - Evaluated V1 on 150 deterministic samples (5 per folder):
    - **Supported species (`N = 20`)**: `3 / 20` (**15.0%**) species accuracy — severe lab-to-field domain shift.
    - **Unsupported species (`N = 130`)**: `97 / 130` (**74.6%**) forced into wrong V1 classes at `conf >= 0.70` (`68 / 130` / **52.3%** at `conf >= 0.90`).
- **Next Phase**: Phase 10B — Online Dataset Research & Acquisition (`docs/V2_DATASET_REGISTRY.md` & `dataset_registry.json`).

## Phase 10B — Online Dataset Research & Acquisition (2026-12-08)
- **Status**: `PHASE_10B_COMPLETE`
- **Registry Created**: `docs/V2_DATASET_REGISTRY.md` and `plant-disease-v2/dataset_registry.json` covering all 14 dataset categories (PlantVillage, PlantDoc, PlantWild V1/V2, FGVC8, Rice, Wheat/Maize/Cotton/Groundnut/Citrus, 30-species local dataset, Rice/Soybean/Corn seeds, and OOD negatives).
- **Verified Local & Downloaded Datasets Ready for Phase 10C**:
  1. **PlantVillage (Color)**: `54,305` images (`38` classes, `14` species, `CC0 1.0`) — local V1 (`plant-disease/data/`).
  2. **User 30-Species Plant Dataset**: `15,715` images (`30` species, species-only supervision) — local (`d:/intern project/<species>/`).
  3. **PlantDoc-Dataset**: `2,573` extracted images (`2,336` train across `28` classes; `236` test across `27` classes; `CC-BY-4.0`) — downloaded via GitHub archive (`938.81 MB`) into `plant-disease-v2/data/plantdoc/`.
- **Rejected / Deferred**:
  - `Naagar/cornseedsdataset` (`MIT`) inspected and **REJECTED** (Jekyll HTML/CSS website template, 0 seed images).
  - `PlantWild` (`CC-BY-NC-ND-4.0`, `2.58 GB`) deferred pending explicit user permission for large download; Kaggle/Mendeley/Roboflow datasets deferred because no API credentials (`~/.kaggle/kaggle.json`) are configured.
- **Next Phase**: Phase 10C — Dataset Cleaning, Unified Taxonomy & Leakage-Safe Splitting.

## Phase 10C — Unified Agricultural Dataset Engineering (2026-12-08)
- **Status**: `PHASE_10C_COMPLETE`
- **Unified Taxonomy**: `40` canonical plant species/crop categories (`14` with disease annotations, `26` species-only) and `21` disease/health conditions (`healthy` + `20` standardized diseases) saved in `taxonomy.json`, `species_classes.json`, `disease_classes.json`, `species_aliases.json`, `species_disease_compatibility.json`.
- **Full 72,593-Image Audit (`src/audit_dataset.py`, `reports/dataset_audit.json`)**:
  - Valid decoded images: `72,592` (`PlantVillage`: `54,305`, `User 30-Species`: `15,715`, `PlantDoc`: `2,572`).
  - Quarantined at audit: `1` (`PlantDoc_Examples.png` unlabelled collage).
  - WebP safely converted: `3` (`tobacco/*.webp` -> `data/converted_webp/`, originals preserved).
  - Duplicate audit: `72` exact SHA-256 excess, `211` exact 64-bit dHash excess, `202` multi-image duplicate groups (`2` cross-dataset, `12` species-conflicting, `21` disease-conflicting).
- **Manifest & Leakage-Safe Splits (`src/prepare_dataset.py`, `data/unified_manifest.csv`, `splits/*.csv`)**:
  - `train`: `39,899` | `val`: `7,981` | `test`: `7,982`
  - Protected holdouts: `protected_v1_val`: `8,145`, `protected_v1_test`: `8,145`, `protected_plantdoc_test`: `236`, `protected_regression_eval`: `150`
  - Excluded/quarantined in splitting: `37` (`quarantined_conflicting_label`), `17` (`excluded_duplicate_of_protected`)
  - Species-only (disease masked `0`): `15,715` | Disease-labelled (mask `1`): `56,877` | Explicit healthy: `15,931`.
- **Next Phase**: Phase 10D — V1 External Benchmark & V2 Architecture Experiments.

## Phase 10D — WSL2 Recovery, GPU Verification & Architecture Selection (2026-12-08)
- **Status**: `PHASE_10D_COMPLETE`
- **WSL2 Storage Migration & GPU Recovery**:
  - Backed up `ext4.vhdx` (`13.03 GiB`) to `D:\WSL_Backup\ext4.vhdx.bak` (SHA-256 verified: `2D2C9F374C1CD6D9F90FDC0E224D064AFE0603D6FE29F745488F88CFD4D0085B`).
  - Migrated WSL2 `Ubuntu` via `wsl --manage Ubuntu --move "D:\WSL\Ubuntu"` and configured `C:\Users\Naveen Narayanan\.wslconfig` (`swapFile=D:\\WSL\\swap.vhdx`).
  - Recovered `C:` from `0 B` free to `13.63 GB` free (`D:` `104.09 GB` free).
  - Repaired 5 cached packages (`optree`, `requests`, `python-dateutil`, `pytest`, `scipy`) in `~/v2_gpu_venv`; `pip check` passed.
  - Verified RTX 4060 GPU compute (`TF 2.22.0`, `Keras 3.16.0`, `CUDA 12.9`, `cuDNN 9.29`): `MatMul` & `Conv2D` + `GradientTape` on `GPU:0`, `303.7 samples/sec` at `batch_size=32`.
- **V1 Validation Baseline (`splits/val.csv`, `N = 7,981`, `reports/v1_validation_baseline.json`)**:
  - Overall species acc `70.48%` (`0.2819` macro F1); V1-supported `92.96%`; unsupported `0.0%` (`1,341/1,930` forced at `conf >= 0.70`); PlantDoc `41.28%` sp / `34.56%` dis; User-30 `2.75%` sp.
- **Pilot Experiments (`src/train_pilot.py`, 3 epochs, `batch_size=32`, RTX 4060)**:
  - `arch_a_combined_resnet50`: `71.77%` sp (`0.2721` F1), `95.78%` dis, `4.37%` User-30, `69.11%` PlantDoc.
  - `arch_b_multitask_resnet50_natural`: `85.05%` sp (`0.7046` F1), `88.49%` dis, `60.92%` User-30, `32.72%` PlantDoc.
  - `arch_b_multitask_resnet50_balanced`: `86.22%` sp (`0.7275` F1), `89.06%` dis, `62.13%` User-30, `67.89%` PlantDoc.
  - **`arch_c_multitask_efficientnet_b0` (WINNER)**: **`87.17%`** sp (**`0.7549`** F1), `89.70%` dis (`0.8440` F1), `86.37%` joint, **`65.74%`** User-30, **`70.64%`** PlantDoc, `4.73M` params, `192.8s` total.
- **Verification**: Restored `plant-disease/models/resnet50_stage1_best.keras` from backup after checksum drift check; `11/11` V2 tests passed in WSL2 (`pytest -v`). Report saved to `plant-disease-v2/reports/V2_ARCHITECTURE_SELECTION.md`.
- **Next Phase**: Phase 10E — Full Two-Stage Training of Multi-Task EfficientNetB0 & Evaluation.

## Phase 10E — Full Multi-Task EfficientNetB0 Training & Optimization (2026-12-08)
- **Status**: `PHASE_10E_COMPLETE`
- **Training Configuration**: `plant-disease-v2/configs/v2_train_config.json`, executed via `plant-disease-v2/src/train_full.py` on WSL2 RTX 4060 GPU (`TF 2.22.0`, `Keras 3.16.0`, `CUDA 12.9`, `cuDNN 9.29`, `source_balanced` sampling: `27,645` samples/epoch = `10,000` PlantVillage + `11,117` User-30 + `6,528` PlantDoc `4x`).
- **Stage 1 (Frozen Backbone, 8 epochs, `Adam 1e-3`)**:
  - `val_species_acc`: `89.19%` (`0.7891` macro F1) | `val_disease_acc`: `91.82%` (`0.8661` macro F1) | `joint_acc`: `89.76%` | `user_30`: `69.70%` | `plantdoc`: `71.56%` | `plantvillage`: `98.21%` | `selection_score`: `0.7705`.
- **Stage 2 (Selective Fine-Tuning `block6a`+, Backbone BN Frozen, 15 epochs, `Adam 1e-5`)**:
  - `val_species_acc`: **`92.14%`** (**`0.8396`** macro F1) | `val_disease_acc`: **`95.17%`** (**`0.9137`** macro F1; `95.25%` compatibility-resolved) | `joint_acc`: **`94.03%`** | `user_30`: **`76.59%`** (`0.7713` F1) | `plantdoc`: **`77.98%`** (`0.7618` F1) | `plantvillage`: **`99.36%`** (`0.9919` F1) | `selection_score`: **`0.8270`**.
- **Selected Model**: `plant-disease-v2/models/planthealth_v2_best.keras` (`50,227,062` bytes, SHA-256: `432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`).
- **Artifacts**: `v2_stage1_history.csv`, `v2_stage2_history.csv`, `v2_training_history.json`, `v2_training_summary.json`, `v2_validation_metrics.json`, `v2_validation_classification_report.csv`, `v2_species_confusion_matrix.csv|png`, `v2_disease_confusion_matrix.csv|png`, `v2_training_curves.png`, `v2_per_source_comparison.png`, `v2_model_checksums.json`.
- **Next Phase**: Phase 10F — Held-Out Evaluation, OOD/Rejection Calibration & Promotion Gate Audit.

## Phase 10F — Independent Held-Out Evaluation, OOD Calibration & Promotion Audit (2026-12-08)
- **Status**: `PHASE_10F_COMPLETE` | **Promotion Decision**: **`PROMOTION_APPROVED_WITH_LIMITATIONS`**
- **Checkpoint & Reproducibility**: Verified `planthealth_v2_best.keras` SHA-256 (`432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`), `0.0` deterministic inference diff, and `7/7` V1 baseline checksums unchanged. Native Windows CPU (`TF 2.18.1`) verified (`1.22s` load, `197.1 ms` inference).
- **Calibration (`splits/val.csv`, `N = 7,981`)**: `T_species = 1.3056` (ECE `0.01591` -> `0.00680`), `T_disease = 1.3498` (ECE `0.01561` -> `0.00548`). Frozen thresholds (`conf >= 0.70`, `margin >= 0.15`) in `calibration_config.json` and `frozen_evaluation_config.json`.
- **Independent OOD Split (`splits/ood_calibration.csv`: 911; `splits/ood_test.csv`: 920; `0` duplicates)**:
  - Held-out OOD test: `energy_score` AUROC `0.8606` (AUPRC `0.9659`); at frozen `0.70 / 0.15`: `95.4%` non-plant rejection (`4.6%` FAR), `70.0%` seed rejection (`30.0%` FAR), `40.75%` unknown-flower rejection (`59.25%` FAR).
- **Held-Out Test Results (`reports/v2_final_test_metrics.json`, `reports/v1_vs_v2_comparison.csv`)**:
  - `splits/test.csv` (`N = 7,982`): Species **`91.94%`** (`95% CI: [91.36%, 92.57%]`, macro F1 `0.8316`, top-3 `96.97%`), Masked Disease (`N = 5,758`) **`94.67%`** (`0.9024` F1; `94.76%` compat), Joint **`93.54%`**, PlantVillage `99.48%`, User-30 `75.90%`, PlantDoc `75.77%`, V1-supported (14) `97.32%`, New (26) `75.04%`. Accepted at `0.70 / 0.15`: `98.11%` acc at `88.05%` coverage.
  - `splits/protected_v1_test.csv` (`N = 8,145`): Species **`99.37%`**, Disease `96.99%`, Joint **`96.49%`**.
  - `splits/protected_plantdoc_test.csv` (`N = 236`): Species **`73.73%`** (vs V1 `51.27%`), Disease **`69.49%`** (vs V1 `44.07%`), Joint **`50.42%`** (vs V1 `26.69%`).
  - `splits/protected_regression_eval.csv` (`N = 150`, regression check): **`74.67%`** (vs V1 `2.67%`).
- **Promotion Gates**: **8 / 8 PASSED** (`protected_v1_test_species_acc`, `protected_v1_test_joint_acc`, `v2_test_species_acc`, `v2_test_species_macro_f1`, `v2_test_user30_species_acc`, `protected_plantdoc_test_species_acc`, `v2_test_disease_acc_masked`, `v2_test_disease_macro_f1_masked`).
- **Artifacts**: `src/calibrate.py`, `src/evaluate_final.py`, `src/explainability.py`, `reports/V2_FINAL_EVALUATION_REPORT.pdf`, `reports/v2_error_analysis.md`, `reports/gradcam/*.png`, `reports/v2_reliability_diagrams.png`, `reports/v2_risk_coverage_and_ood.png`.
- **Next Phase**: Phase 10G — Streamlit UI Integration (only after user approval, preserving V1 fallback).

## Phase 10G — Professional PlantHealth AI V2 Streamlit Integration (2026-12-08)
- **Status**: `PHASE_10G_COMPLETE` (live Chrome DevTools browser automation unavailable because `DevToolsActivePort` was not active; verified via Streamlit `AppTest`, native Windows CPU inference, and live Uvicorn/Streamlit server on `http://localhost:8502`).
- **OOD Taxonomy Audit & Correction (`reports/v2_ood_evaluation_corrected.json`)**:
  - Confirmed `Sunflower` is a supported V2 species in `species_classes.json`; `200` `flower_sunflowers` images in `splits/ood_test.csv` were mislabeled as `unknown_plant_species` (`89.5%` predicted `Sunflower`, `97.73%` accepted accuracy at `88.0%` coverage).
  - Preserved original `v2_ood_evaluation.json` and computed corrected OOD accounting (`N = 720` truly OOD: `200` `flower_tulips`, `500` `non_plant_object`, `20` `agricultural_seed`) using frozen `0.70 / 0.15` thresholds: overall OOD rejection **`87.5%`** (`FAR 12.5%`), Non-plant **`95.4%`**, Seeds **`70.0%`**, Unknown flowers (`tulips`) **`69.5%`**, Energy AUROC **`0.9728`** (AUPRC **`0.9975`**).
- **V2 Streamlit Application (`plant-disease-v2/`)**:
  - Created `app.py`, `.streamlit/config.toml`, `src/model_loader.py`, `src/inference_v2.py`, `src/ui_components.py`, `requirements.txt`, `README.md`.
  - Features: 5-section navigation (`Plant Identification`, `Leaf Disease Analysis` with required leaf-confirmation safeguard, `Model Performance` from saved JSON/CSV/PNG artifacts, searchable 40-species `Supported Plants and Diseases` catalogue, `About and Limitations`), calibrated temperature scaling (`T_species=1.3056`, `T_disease=1.3498`), frozen `0.70 / 0.15` rejection, species-only disease abstention, optional Grad-CAM, optional explicit V1 research comparison, file/dimension guards, and SHA-256 stale-prediction prevention.
- **Automated Tests (`tests/test_v2_app_and_inference.py`)**: **`20 / 20` passed** (`22.09s`) on native Windows CPU (`Python 3.11.9`, `TF 2.18.1`), including `AppTest` navigation across all 5 views, real trained-model inference, guards, and V1/V2 checksum preservation.
- **Next Phase**: Phase 10H — Final Packaging & Release Audit.

## Phase 10H — Final Independent Audit, Reproducibility & Release Packaging (2026-12-08)
- **Status**: `PHASE_10H_COMPLETE` | **Final Release Classification**: **`READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS`**
- **Original Deliverables Preserved**:
  - `submission/ConnectTel_Customer_Churn.zip` (`2,229,734` bytes, SHA-256 `2e522d68b51cba19835446e70e63810c44636dfbb8a0569059eb33165117f388`, `5/5` tests).
  - `submission/PlantHealth_AI.zip` (`109,392,932` bytes, SHA-256 `e517faf7404451fc5cc6a3e0f1aba63a6b35dccf8e2304a8fdd5596b25c07c00`, `11/11` tests).
  - `7/7` V1 baseline checksums and `planthealth_v2_best.keras` (`432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`) verified unchanged.
- **Portability & Licensing**: Made `src/model_loader.py` and `app.py` standalone-portable (no `D:\intern project` or V1 requirement); added `requirements-training.txt`, `start_app.ps1`, `DATASET_ATTRIBUTION.md`, `MODEL_CARD.md`, `CHECKSUMS.sha256`, `reports/FINAL_V2_AUDIT_REPORT.md`, and `reports/FINAL_V2_RELEASE_REPORT.md`. Excluded unauthorized raw user images from public ZIP.
- **V2 Release Package**: `submission/PlantHealth_AI_V2.zip` (`60,782,508` bytes, `105` files, SHA-256 `541fd88523d44fdd5d61a6f4fa4ff9d0bbdd5e7ee27160ed1e14b485d54dc8da`), verified via isolated temp-dir extraction smoke test (`STANDALONE_EXTRACTED_SMOKE_OK`).
- **Automated Tests**: ConnectTel `5/5`, PlantHealth V1 `11/11`, PlantHealth V2 `20/20` (`36/36` total). Live Chrome DevTools browser QA remains `PENDING` (manual checklist provided).

## Phase 10B — Online Dataset Research & Acquisition (2026-12-08)
- **Status**: `PHASE_10B_COMPLETE`
- **Registry Created**: `docs/V2_DATASET_REGISTRY.md` and `plant-disease-v2/dataset_registry.json` covering all 14+ agricultural, seed, and OOD categories.
- **Ready Local + Downloaded Datasets**:
  1. **PlantVillage (`plant-disease/data/plantvillage dataset/color`)**: `54,305` images (`14` species, `38` classes, `CC0 1.0`).
  2. **User 30-Species Plant Folders (`d:/intern project/<species>/`)**: `15,715` images (`30` species, species-only supervision).
  3. **PlantDoc (`plant-disease-v2/data/plantdoc_clean/`)**: `1,521` valid real-world images (`1,285` train across `28` classes + `236` test across `27` classes, `CC-BY-4.0`). *(Note: GitHub's dynamic zipball truncated mid-stream; 1,521 valid images were extracted and verified, corrupt zip removed.)*
- **Rejected During Inspection**: `Naagar/cornseedsdataset` (`MIT`) — inspected clone and confirmed it is a Jekyll HTML/CSS template with 0 seed images; deleted.
- **Deferred (Credentials / Large Download Policy)**:
  - **PlantWild (`uqtwei2/PlantWild`, `CC-BY-NC-ND-4.0`)**: `2.58 GB` (`plantwild.zip`) — deferred pending user permission for large download.
  - **Kaggle / Mendeley / Roboflow datasets** (Plant Pathology FGVC8, Rice Leaf Disease, Wheat/Maize/Cotton/Groundnut/Citrus, Soybean Seeds): blocked due to missing `~/.kaggle/kaggle.json` / Mendeley API 400.
- **Next Phase**: Phase 10C — Unified Dataset Cleaning, Taxonomy, Image-Type & Seed/OOD Audit, and Leakage-Safe Splitting.
