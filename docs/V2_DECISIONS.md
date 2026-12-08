# PlantHealth AI V2 — Engineering & Architectural Decisions

## V2-DEC-001: Strict V1 Isolation & Backup (2026-12-08)
- **Context**: V1 (`plant-disease/` and `submission/PlantHealth_AI.zip`) is a verified internship deliverable (`98.33%` ResNet50, `95.52%` Custom CNN) that must remain untouched until V2 passes all promotion gates.
- **Decision**: Created `backups/plant-disease-v1-20261208/` and isolated all V2 development inside `plant-disease-v2/` with baseline SHA-256 checksums saved in `plant-disease-v2/reports/v1_checksums_baseline.json`.

## V2-DEC-002: Root Cause of V1 External Species Misclassification (2026-12-08)
- **Context**: V1 misidentified species on external leaf/seed images.
- **Verified Finding**: Code/preprocessing audit confirmed `0.0` discrepancy between `inference.py` and `resnet50.preprocess_input`. Testing 150 samples across the 30 newly added folders proved the failures stem from (1) closed-set 14-species training forcing 26 unsupported species into V1 classes (`74.6%` at `conf >= 0.70`), (2) lab-to-field domain shift dropping even supported-species accuracy to `15.0%` (`3/20`), and (3) absence of image-type (`leaf` vs `seed`/non-leaf) rejection.

## V2-DEC-003: Species-Only Supervision Policy for the 30 User Folders (2026-12-08)
- **Context**: The 30 newly added folders (`15,715` images) have species folder names (`almond`, `aloevera`, ..., `zaitun`) and no disease annotations.
- **Decision**: Per Phase 10 Section 5, use these 15,715 images for **species supervision only** (via masked multi-task or hierarchical species heads) and **never** invent disease or `healthy` labels for them. Also inspect image types (`leaf` vs `whole_plant`/`fruit`/`seed`) and corrupted/`.webp` files during Phase 10C cleaning.

## V2-DEC-004: Canonical Taxonomy & Crop Disambiguation (2026-12-08)
- **Context**: Combining PlantVillage, PlantDoc, and the 30 Indonesian/English user folders introduced overlapping and ambiguous names (`jagung`/`Corn`, `soyabean`/`Soybean`, `Bell_pepper` vs `chilli`, `Orange` vs `jeruk_bali`, `sawi`).
- **Decision**: Standardized `40` canonical crop/species categories (`species_classes.json`) and `21` conditions (`disease_classes.json`: `healthy` + `20` diseases). Kept `Bell Pepper` (*Capsicum annuum* sweet) distinct from `Chilli` (*Capsicum annuum/frutescens* pungent), and `Orange` (*Citrus sinensis*) distinct from `Pomelo` (*Citrus maxima* / `jeruk_bali`). Quarantined `37` conflicting-label duplicate images and excluded `17` duplicate images overlapping protected evaluation sets.

## V2-DEC-005: Seed & OOD Detection Scope in V2 (2026-12-08)
- **Context**: No verified seed-disease dataset was acquired in Phase 10B, and `user_30_species` has no seed-specific labels.
- **Decision**: V2 will not claim seed disease diagnosis. Unsupported/non-leaf/seed rejection will be handled via OOD/confidence/entropy thresholds in Phase 10F and explicitly evaluated on an independent negative/OOD test set before claiming any rejection capability.

## V2-DEC-006: WSL2 Storage Migration & Memory Safeguards (2026-12-08)
- **Context**: `C:` drive reached `0 B` free, causing `Wsl/Service/E_UNEXPECTED` and `[Errno 30] Read-only file system`, and sequential 4-model training hit host RAM exhaustion on `ReadFile`.
- **Decision**: Backed up `ext4.vhdx` to `D:\WSL_Backup\ext4.vhdx.bak` (SHA-256 verified), migrated WSL2 `Ubuntu` to `D:\WSL\Ubuntu` via `wsl --manage Ubuntu --move`, relocated WSL swap to `D:\WSL\swap.vhdx` via `.wslconfig`, bounded `tf.data` prefetching to `prefetch(2)`, and added `tf.keras.backend.clear_session()` + `gc.collect()` between models.

## V2-DEC-007: Architecture C (Multi-Task EfficientNetB0 + Source-Balanced Sampling) & Promotion Gates (2026-12-08)
- **Context**: Pilot comparison on `splits/val.csv` (`N = 7,981`) showed Architecture A fails on species-only crops (`4.37%`), while source-balanced multi-task EfficientNetB0 (`4.73M` params) beat both ResNet50 variants (`87.17%` species acc, `0.7549` macro F1, `70.64%` PlantDoc, `65.74%` User-30, `~1.7x–2.4x` faster).
- **Decision**: Select `arch_c_multitask_efficientnet_b0` with source-balanced sampling for Phase 10E two-stage training, and lock predefined promotion gates in `plant-disease-v2/reports/V2_ARCHITECTURE_SELECTION.md` prior to touching `test.csv`.

## V2-DEC-008: Phase 10E Fine-Tuning Scope & Memory Safeguards (2026-12-08)
- **Context**: Full two-stage EfficientNetB0 training (`27,645` balanced samples/epoch) initially hit `ResourceExhaustedError` on `ReadFile` in Stage 2 Epoch 2 under `AUTOTUNE` parallel decoding.
- **Decision**: Bounded `tf.data` decoding to `num_parallel_calls=4`, `shuffle(2048)`, `prefetch(2)`, and `gc.collect()` per epoch; unfroze `block6a_expand_conv` upward (`60` backbone layers) while keeping all `49` backbone `BatchNormalization` layers frozen at `lr=1e-5`. Selected `stage2_finetuned` (`selection_score=0.8270` vs `0.7705` Stage 1) and froze `planthealth_v2_best.keras` for Phase 10F held-out evaluation.

## V2-DEC-009: Phase 10F Calibration, Frozen Thresholds & Promotion Classification (2026-12-08)
- **Context**: All 8 locked quantitative promotion gates passed on held-out `test.csv`, `protected_v1_test.csv`, and `protected_plantdoc_test.csv`; temperature scaling reduced ECE by 57–65%; non-plant OOD rejection reached `95.4%`, while visually similar unknown flowering species (`sunflowers`, `tulips`) still showed `59.25%` FAR under `0.70 / 0.15` and seed disease diagnosis remains unsupported.
- **Decision**: Classify V2 as **`PROMOTION_APPROVED_WITH_LIMITATIONS`**. Freeze `calibration_config.json` (`T_species=1.3056`, `T_disease=1.3498`, `conf>=0.70`, `margin>=0.15`) and `frozen_evaluation_config.json`, require leaf/plant guidance in UI disclaimers, and block seed disease diagnosis claims.

## V2-DEC-010: OOD Sunflower Taxonomy Correction & V2 Streamlit Safeguards (2026-12-08)
- **Context**: `ood_test.csv` mistakenly included `200` `flower_sunflowers` images under `unknown_plant_species` despite `Sunflower` being one of the 40 supported V2 crops.
- **Decision**: Preserved `v2_ood_evaluation.json` and recorded corrected accounting in `v2_ood_evaluation_corrected.json` (`N = 720` truly OOD, `87.5%` overall rejection, `0.9728` Energy AUROC) without altering frozen thresholds or model weights. Implemented V2 Streamlit UI (`plant-disease-v2/app.py`) with explicit leaf confirmation for disease analysis, species-only abstention for 26 crops, and SHA-256-keyed stale-result clearing.

## V2-DEC-011: Standalone Release Packaging & Local Research Licensing (2026-12-08)
- **Context**: `user_30_species` (`15,715` images) lacks explicit public redistribution licensing, and `model_loader.py` needed folder-name-independent checkpoint resolution for standalone ZIP execution.
- **Decision**: Packaged `submission/PlantHealth_AI_V2.zip` (`105` files, `60.78 MB`) with `planthealth_v2_best.keras`, inference/UI/test/report artifacts only (excluding raw user images and redundant checkpoints), fixed standalone checkpoint resolution + optional V1 detection, and classified the V2 release as `READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS`.
