# PlantHealth AI V1 — Plant Leaf Disease Classification

Original **Persevex AI Internship** computer vision deliverable (`CV-01`–`CV-21`) for classifying healthy and diseased plant leaves across 38 combined PlantVillage classes. *(For the expanded 40-species multi-task extension with calibration and OOD rejection, see [`../plant-disease-v2/README.md`](../plant-disease-v2/README.md).)*

---

## Problem Statement

Early visual identification of crop leaf diseases helps growers intervene before yield loss spreads, but manual inspection is slow and error-prone. V1 benchmarks a scratch CNN against two-stage `ResNet50` transfer learning on the 38-class PlantVillage dataset and serves predictions via Streamlit.

---

## What the Project Does

- Audits and deduplicates PlantVillage (`54,305` images, `0` corrupted) using perceptual dHash grouping before a leakage-safe `70/15/15` stratified split (`38,015` train / `8,145` val / `8,145` test).
- Classifies **38 combined plant-condition classes** across **14 plant species** (note: combined classes encode `(species, disease)` jointly, not independent species vs. disease heads).
- Trains a **Custom CNN** from scratch (`Conv2D`, `MaxPooling2D`, `BatchNormalization`, `Dropout`, `Flatten`, `Dense`) with `[0, 1]` scaling.
- Trains **ResNet50** with ImageNet weights and `resnet50.preprocess_input` in two stages: frozen-backbone head training (`8` epochs) followed by selective upper-layer fine-tuning (`12` epochs) with backbone `BatchNormalization` frozen.
- Uses `EarlyStopping` (`restore_best_weights=True`) and `ModelCheckpoint` (`save_best_only=True`).
- Exports `models/plantdiseasemodel.h5`, generates `reports/Evaluation_Report.pdf`, and provides an interactive Streamlit application (`app.py`).

---

## Dataset & Verified Results (`splits/test.csv`, `N = 8,145`)

| Metric | Result |
|---|---|
| **Dataset** | PlantVillage (Color, `CC0 1.0`) |
| **Total Images** | `54,305` (`38,015` train / `8,145` val / `8,145` test) |
| **Plant Categories** | `14` |
| **Combined Classes** | `38` |
| **Custom CNN Test Accuracy** | **`95.52%`** (PDF target `> 70%`) |
| **ResNet50 Test Accuracy** | **`98.33%`** (PDF target `> 90%`, macro F1 `0.9807`) |
| **Automated Tests** | **11 passed** (`pytest -v`) |

---

## Training Methodology & Visualizations

- **Input**: `224 x 224` RGB (`[0, 1]` for Custom CNN; `resnet50.preprocess_input` for ResNet50 — no double normalization).
- **Augmentation (Training Only)**: Horizontal flip, random rotation (`0.15`), random zoom (`0.15`).

| ResNet50 Training Curves | ResNet50 Confusion Matrix (38 Classes) | 10 Seeded Test Predictions |
| :---: | :---: | :---: |
| ![ResNet50 History](reports/05_resnet50_history.png) | ![ResNet50 CM](reports/07_resnet50_confusion_matrix.png) | ![10 Test Predictions](reports/08_10_random_test_predictions.png) |

---

## What the Project Does Not Do

- Does **not** support plant species outside the 14 PlantVillage crops.
- Does **not** recognize every agricultural disease or pest.
- Does **not** reliably generalize to unconstrained field/internet photos (lab-to-field domain shift).
- Does **not** support seed disease diagnosis or open-set unknown-input rejection.
- Does **not** guarantee high softmax confidence equals real-world correctness.
- Does **not** prescribe pesticides/treatments or replace agricultural experts/lab diagnostics.

---

## Installation & Execution

```powershell
cd plant-disease
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py --server.port 8501
```
*(Execute `01CustomCNN.ipynb` and `02TransferLearning.ipynb` after placing PlantVillage in `plant-disease/data/`.)*
