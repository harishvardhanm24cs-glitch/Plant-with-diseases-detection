# PlantHealth AI V2 — Independent Devil's Advocate Audit Report

**Audit Date**: 2026-12-08 | **V2 Status**: `PROMOTION_APPROVED_WITH_LIMITATIONS` | **Release Status**: `READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS`

## 1. Original Persevex PDF Compliance (V1 & Churn Preserved)
- Verified against `docs/REQUIREMENTS_TRACEABILITY.md` (`selected-internship-projects-internship-projects-2026-11-13.pdf`, 7 pages in conversation artifact store):
  - **ConnectTel Customer Churn (pp. 2–4)**: `CH-01..CH-18` all `PASS` (`XGBoost` test ROC-AUC `0.8477`, Recall `0.7540`, F1 `0.6366`; `5/5` `pytest` passed).
  - **PlantHealth AI V1 (pp. 5–7)**: `CV-01..CV-21` and `CV-TGT-01..02` all `PASS` (`Custom CNN` `95.52%`, `ResNet50` `98.33%`, `plantdiseasemodel.h5` intact).
  - **V1 Checksums**: `7/7` baseline checksums in `v1_checksums_baseline.json` verified unchanged.

## 2. Devil's Advocate Objections, Evidence & Resolutions
1. **OOD Sunflower Annotation Error (`HIGH`)**: `splits/ood_test.csv` mislabeled `200` `flower_sunflowers` images as `unknown_plant_species`, even though `Sunflower` is in `species_classes.json`.  
   **Resolution**: Preserved original `v2_ood_evaluation.json`; generated `v2_ood_evaluation_corrected.json` (`N = 720` truly OOD, `87.5%` rejection, `Energy AUROC = 0.9728`) without changing frozen thresholds. Audited `ood_calibration.csv`: `daisy`, `dandelion`, `roses` are all outside the 40 species (`wheat_grains` has `1` seed image). Disclosed that `flower_tulips` (`69.5%` rejection) represents tulips, not all unknown plant species.
2. **Standalone Portability Bug (`HIGH`)**: `src/model_loader.py` previously resolved `v2_dir.parent / frozen["model_path"]` (assuming parent folder name `plant-disease-v2`) and `app.py` assumed `plant-disease/` existed for V1 comparison.  
   **Resolution**: Updated `model_loader.py` to resolve `v2_dir / "models" / Path(frozen["model_path"]).name` first and added `is_v1_available()` so `app.py` disables V1 comparison gracefully in standalone mode. Verified via extracted ZIP smoke test.
3. **Browser Visual QA Unavailable (`MEDIUM`)**: Chrome DevTools MCP could not connect (`DevToolsActivePort` missing).  
   **Resolution**: Marked live browser visual verification as `PENDING (manual verification required)` rather than claiming PASS; verified all 5 UI views via Streamlit `AppTest` (`20/20` tests passed) and live server startup on `http://localhost:8502`.
4. **User-Supplied Dataset Licensing (`MEDIUM`)**: `user_30_species` (`15,715` images) has no explicit public redistribution license.  
   **Resolution**: Excluded all raw user-supplied images and OOD archives from `submission/PlantHealth_AI_V2.zip` and classified the release as local research/demo use only (`DATASET_ATTRIBUTION.md`).
