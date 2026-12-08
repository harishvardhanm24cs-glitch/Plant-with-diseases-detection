# PlantHealth AI — Plant Disease Classification (`COMPLETE`)

38-class PlantVillage leaf disease classification using a scratch Custom CNN (`>70%` target) and two-stage ImageNet-pretrained `ResNet50` transfer learning (`>90%` target), with duplicate-aware disjoint 70/15/15 splits, fresh-process `.h5` reload verification, PDF evaluation reporting, and a Streamlit inference app.

## Technology Stack
- Python `3.11.9`, `tensorflow==2.18.1`, `keras==3.16.0`, `numpy==2.0.2`, `scikit-learn==1.6.1`, `pillow==11.3.0`, `opencv-python-headless==4.14.0.94`, `streamlit==1.68.0`, `fpdf2==2.9.0`, `pytest==9.2.0` (pinned in `requirements.txt`).

## Dataset Source & Verified Audit
- **Kaggle**: `abdallahalidev/plantvillage-dataset` (https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **Audited `color/` subset**: `54,305` images across `38` classes (`0` corrupted files, `21` exact SHA-256 duplicates, `31` dHash excesses).
- **Disjoint Splits (`SEED=42`)**: `38,015` train (`70.0%`) / `8,145` val (`15.0%`) / `8,145` test (`15.0%`), `0` cross-split SHA-256 or dHash overlap, all 38 classes in every split (`splits/audit_summary.json`).

## Installation & Verification
```bash
cd plant-disease
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```
*Verified*: `10 passed in 62.34s` (`test_data_pipeline.py`, `test_cnn_baseline.py`, `test_resnet_transfer.py`, `test_evaluate_models.py`, `test_inference_and_app.py`).

## Training & Evaluation Results (Measured)
- **Custom CNN** (`python -m src.train_cnn --epochs 20 --batch-size 32`): Held-out Test Accuracy = **`95.52%`** (`0.9552`), Macro F1 = `0.9344` (exceeds `>70%` target).
- **ResNet50 Two-Stage Transfer Learning** (`python -m src.train_resnet50 --stage1-epochs 8 --stage2-epochs 12 --batch-size 32`): Stage 1 `val_acc = 96.84%` -> Stage 2 `val_acc = 98.64%`; Held-out Test Accuracy = **`98.43%`** (`0.9843`), Macro F1 = `0.9816` (exceeds `>90%` target).
- **Held-Out Evaluation & H5 Export** (`python -m src.evaluate_models`): Exports `models/plantdiseasemodel.h5` (`92.44 MB`, fresh-process reload `RELOAD_OK (None, 38) 0.0`) and `reports/Evaluation_Report.pdf`.

## Run Streamlit Demo
```bash
cd plant-disease
streamlit run app.py
```

## Known Limitations
- PlantVillage images are captured in controlled lab lighting; real-world field photos experience domain shift, and softmax confidence is not calibrated diagnostic certainty.
- `reports/custom_cnn_history.json` from the manual Custom CNN run is absent (not fabricated); Custom CNN metrics are measured directly from `models/custom_cnn_best.keras` on `val.csv` (`0.7882`) and `test.csv` (`0.9552`).
