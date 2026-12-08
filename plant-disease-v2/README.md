# PlantHealth AI V2 — Multi-Task Plant Species & Leaf Disease Screening

Advanced engineering extension built beyond the original Persevex internship requirements, expanding PlantHealth AI from **14 lab crops** to **40 plant species** and **21 disease/health conditions** with **masked multi-task learning**, **temperature-scaled probability calibration**, **OOD/uncertainty rejection**, **species–disease compatibility enforcement**, and **Grad-CAM explainability**.

- **Model Promotion Status**: `PROMOTION_APPROVED_WITH_LIMITATIONS` (all 8 locked quantitative gates passed)
- **Release Classification**: `READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS` (local research & controlled demonstration use)

---

## Table of Contents

- [Why V2 Was Developed](#why-v2-was-developed)
- [V2 Solution & Architecture](#v2-solution--architecture)
- [Dataset Engineering](#dataset-engineering)
- [Training Environment & Methodology](#training-environment--methodology)
- [Final Held-Out Test Results](#final-held-out-test-results)
- [V1 vs. V2 Fair Comparison](#v1-vs-v2-fair-comparison)
- [Corrected Unsupported-Image (OOD) Evaluation](#corrected-unsupported-image-ood-evaluation)
- [Application Features & Visualizations](#application-features--visualizations)
- [What V2 Does & Does Not Do](#what-v2-does--does-not-do)
- [Installation, Execution & Retraining](#installation-execution--retraining)

---

## Why V2 Was Developed

Root-cause auditing of V1 (`reports/phase10a_root_cause_audit.json`) on 150 external plant images exposed three structural limitations:
1. **Closed-Set Forcing**: `74.6%` (`97/130`) of unsupported species were forced into wrong PlantVillage classes at `confidence >= 0.70` (`52.3%` at `>= 0.90`).
2. **Lab-to-Field Domain Shift**: Even on V1-supported species, external field accuracy dropped to `15.0%` (`3/20`).
3. **Combined Class Coupling & Missing Uncertainty**: Joint 38-class softmax could not separate species recognition from disease diagnosis or abstain on unfamiliar/non-leaf inputs.

---

## V2 Solution & Architecture

V2 replaces the 38-class coupled classifier with a **Multi-Task `EfficientNetB0`** (`4,726,240` parameters):
- **224 × 224 RGB** input using `efficientnet.preprocess_input`.
- Shared `EfficientNetB0` backbone -> `GlobalAveragePooling2D` -> `BatchNormalization` -> `Dropout(0.30)`.
- **Species Head**: `Dense(256, relu)` -> `Dropout(0.21)` -> `Softmax(40)`.
- **Disease Head**: `Dense(256, relu)` -> `Dropout(0.21)` -> `Softmax(21)`, trained with **supervised-count masked cross-entropy** (`disease_supervision_mask == 1` only).
- **Post-Hoc Calibration & Safety**: Temperature scaling (`T_species = 1.3056`, `T_disease = 1.3498`), frozen acceptance thresholds (`max_confidence >= 0.70`, `margin >= 0.15`), and `CompatibilityResolver` (disabling disease output for the 26 species-only crops).

```mermaid
flowchart TD
    IN["Uploaded Image (JPG/JPEG/PNG)"] --> VAL["Size/Dimension/RGB Guards (15 MB, 8192px)"]
    VAL --> EFF["EfficientNetB0 Multi-Task Model (224x224)"]
    EFF --> SP["Species Logits -> Temp Scale (T=1.3056)"]
    EFF --> DIS["Disease Logits -> Temp Scale (T=1.3498)"]
    SP --> REJ{"conf >= 0.70 AND margin >= 0.15?"}
    REJ -- "No" --> UNC["UNCERTAIN_SPECIES: Withhold ID & Disease"]
    REJ -- "Yes" --> SUP{"Species in 14 Disease-Supported Crops?"}
    SUP -- "No (26 species-only)" --> SPONLY["Show Species Only; Disease Unavailable"]
    SUP -- "Yes & Leaf Confirmed" --> COMP["CompatibilityResolver -> Compatible Disease / Health"]
```

---

## Dataset Engineering

| Source Dataset | Role | Valid Images | License |
|---|---|---:|---|
| **PlantVillage (Color)** | Species + disease supervision (14 crops, 38 classes) | `54,305` | `CC0 1.0` |
| **User-Supplied 30-Species** | Species-only supervision (30 crops; 26 new + 4 overlapping) | `15,715` | Unspecified (excluded from public ZIP) |
| **PlantDoc-Dataset** | Real-world field species + disease supervision | `2,572` | `CC-BY-4.0` |
| **Total Valid Before Exclusions** | Unified manifest (`data/unified_manifest.csv`) | **`72,592`** | See [`DATASET_ATTRIBUTION.md`](DATASET_ATTRIBUTION.md) |

- **Leakage-Safe Splitting**: Exact SHA-256 and 64-bit dHash duplicate grouping; `1` unlabelled collage (`PlantDoc_Examples.png`), `37` conflicting-label duplicates, and `17` duplicates overlapping protected sets were quarantined/excluded (`3` `.webp` files converted safely).
- **Eligible Partitions**: `train` (`39,899`), `val` (`7,981`), `test` (`7,982`), plus protected holdouts (`protected_v1_val`: `8,145`, `protected_v1_test`: `8,145`, `protected_plantdoc_test`: `236`, `protected_regression_eval`: `150`).
- **Source-Balanced Training Epoch**: `27,645` samples/epoch (`10,000` PlantVillage + `11,117` User-30 + `6,528` PlantDoc `4x`). Species-only images (`disease_supervision_mask == 0`) contribute **zero** disease loss/gradients and are never assigned `healthy`.

---

## Training Environment & Methodology

- **Hardware**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8 GB` VRAM) via **WSL2 Ubuntu** (`TensorFlow 2.22.0`, `Keras 3.16.0`, `CUDA 12.9`, `cuDNN 9.29`).
- **Stage 1 (Frozen Backbone)**: `8` epochs, `batch_size=32`, `Adam(1e-3)`, `ReduceLROnPlateau`, `EarlyStopping`, `ModelCheckpoint` -> `val_species_acc = 89.19%`, `val_disease_acc = 91.82%`.
- **Stage 2 (Selective Fine-Tuning)**: Unfroze `block6a_expand_conv` upward (`60` layers) with all `49` backbone `BatchNormalization` layers frozen; `15` epochs, `Adam(1e-5)` -> selected `planthealth_v2_best.keras` (`SHA-256: 432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`).

---

## Final Held-Out Test Results (`splits/test.csv`)

| Metric | Result | Notes / Denominator |
|---|---:|---|
| **Species Test Accuracy** | **`91.94%`** | `N = 7,982` (`95% CI: [91.36%, 92.57%]`) |
| **Species Macro F1** | **`0.8316`** | Across all `40` species |
| **Top-3 Species Accuracy** | **`96.97%`** | `N = 7,982` |
| **Disease Test Accuracy (Masked)** | **`94.67%`** | `N = 5,758` disease-labelled subset (`94.76%` compat) |
| **Joint Species-Disease Accuracy** | **`93.54%`** | `N = 5,758` disease-labelled subset |
| **Accepted Species Accuracy** | **`98.11%`** | Conditional on **`88.05%` coverage** (`conf >= 0.70`, `margin >= 0.15`) |
| **Supported Plant Categories** | `40` | `14` disease-supported + `26` species-only |
| **Disease / Health Conditions** | `21` | `20` diseases + `healthy` |
| **Model Parameters** | `4,726,240` | `47.90 MB` `.keras` |
| **Automated Tests** | **`20 passed`** | Native Windows CPU (`TF 2.18.1`, `197.1 ms/img`) |

---

## V1 vs. V2 Fair Comparison

| Evaluation Partition | V1 | V2 | Notes |
|---|---:|---:|---|
| Supported Plant Categories | `14` | **`40`** | +26 new agricultural crops |
| Expanded Test Species Acc (`N = 7,982`) | `70.70%` | **`91.94%`** | V1 cannot predict the 26 new crops (`0%`) |
| Common V1-Supported Species (`N = 6,055`) | `93.20%` | **`97.32%`** | Same 14 crops on `splits/test.csv` |
| Official PlantDoc Test Species (`N = 236`) | `51.27%` | **`73.73%`** | Unseen real-world field benchmark |
| Official PlantDoc Test Joint (`N = 236`) | `26.69%` | **`50.42%`** | Real-world species + disease |
| Regression Collection (`N = 150`) | `2.67%` | **`74.67%`** | Previously inspected regression check |
| Original PlantVillage Joint (`N = 8,145`) | **`98.33%`** | `96.49%` | Slight trade-off for 40-crop generalization |

*(Independence note: `protected_v1_test` is V1's original held-out test split, whereas `protected_regression_eval` was previously inspected during Phase 10A root-cause auditing.)*

---

## Corrected Unsupported-Image (OOD) Evaluation

During Phase 10G auditing, `200` `flower_sunflowers` images in `splits/ood_test.csv` were identified as mislabeled `unknown_plant_species` (since `Sunflower` is one of the 40 supported crops; V2 achieved `97.73%` accepted accuracy on them). Removing those 200 supported images without changing frozen thresholds (`0.70 / 0.15`) yields (`reports/v2_ood_evaluation_corrected.json`, `N = 720`):
- **Overall OOD Rejection**: **`87.5%`** (`630/720` rejected, `12.5%` FAR)
- **Non-Plant Objects (`N = 500`, Imagenette)**: **`95.4%`** rejected (`4.6%` FAR)
- **Agricultural Seeds (`N = 20`, Wikimedia)**: **`70.0%`** rejected (`30.0%` FAR)
- **Unknown Flowering Plants (`N = 200`, `flower_tulips`)**: **`69.5%`** rejected (`30.5%` FAR)
- **Energy Score OOD AUROC**: **`0.9728`** (`AUPRC = 0.9975`)

*(Tulip rejection performance must not be generalized to all unknown plant species worldwide.)*

---

## Application Features & Visualizations

`app.py` provides five sections: **Plant Identification**, **Leaf Disease Analysis** (with required user leaf confirmation), **Model Performance**, **Supported Plants and Diseases**, and **About and Limitations**.

| Training & Validation Curves | Held-Out Species Confusion Matrix | Risk-Coverage & OOD Curves | Grad-CAM Sample |
| :---: | :---: | :---: | :---: |
| ![Training Curves](reports/v2_training_curves.png) | ![Species CM](reports/v2_final_species_confusion_matrix.png) | ![Risk Coverage](reports/v2_risk_coverage_and_ood.png) | ![Grad-CAM](reports/gradcam/gradcam_sample_00.png) |

*(Live Chrome DevTools browser screenshot capture was unavailable; manually captured UI screenshots can be placed in `plant-disease-v2/assets/`.)*

---

## What V2 Does & Does Not Do

### What V2 Does
- Identifies `40` supported crop species and screens `21` conditions across `14` disease-annotated crops.
- Separates species and disease heads, applies temperature scaling, and withholds uncertain predictions (`conf < 0.70` or `margin < 0.15`).
- Disables disease diagnosis on the `26` species-only crops and provides optional Grad-CAM attention overlays.

### What V2 Does Not Do
- Does **not** identify all plant species or diagnose all agricultural diseases.
- Does **not** provide disease diagnosis for the **26 species-only categories** (e.g., Mango, Coconut, Almond, Chilli, Tobacco).
- Does **not** support **seed disease diagnosis** or guarantee rejection of every unknown plant/seed image.
- Does **not** automatically verify that an uploaded photo is a leaf (relies on explicit user confirmation).
- Does **not** perform reliably on all field conditions; weaker species on `test.csv` include **Almond** (`44.44%`), **Chilli** (`57.33%`), **Mango** (`60.27%`), **Tobacco** (`60.56%`), and **Pomelo** (`79.49%`).
- Does **not** replace laboratory diagnostics, prescribe pesticide dosages, or operate as a commercially validated diagnostic product.

---

## Installation, Execution & Retraining

### Native Windows PowerShell (CPU Inference — No GPU/CUDA Required)
```powershell
cd plant-disease-v2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
.\start_app.ps1
```

### Linux / WSL2
```bash
cd plant-disease-v2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
streamlit run app.py --server.port 8502
```

### Optional GPU Retraining (WSL2)
See [`requirements-training.txt`](requirements-training.txt), [`configs/v2_train_config.json`](configs/v2_train_config.json), and [`DATASET_ATTRIBUTION.md`](DATASET_ATTRIBUTION.md) for dataset reconstruction, `src/train_full.py`, `src/calibrate.py`, and `src/evaluate_final.py`.
