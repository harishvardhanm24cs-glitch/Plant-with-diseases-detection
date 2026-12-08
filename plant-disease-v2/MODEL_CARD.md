# Model Card — PlantHealth AI V2 (`planthealth_v2_best.keras`)

## 1. Model Overview
- **Architecture**: Multi-Task `EfficientNetB0` (`MaskedMultiTaskModel`) with shared GAP + BatchNorm + Dropout (`0.30`) and two independent softmax heads: `species` (`40` outputs) and `disease` (`21` outputs).
- **Parameters**: `4,726,240` (`47.90 MB` `.keras` file, SHA-256: `432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`).
- **Training**: Two-stage source-balanced training (`27,645` samples/epoch: `10,000` PlantVillage + `11,117` User-30 + `6,528` PlantDoc `4x`), Stage 1 frozen (`8` ep, `Adam 1e-3`), Stage 2 selective fine-tuning `block6a_expand_conv`+ with backbone BatchNorm frozen (`15` ep, `Adam 1e-5`).
- **Inference Environment**: Verified on WSL2 GPU (`TF 2.22.0`) and native Windows CPU (`TF 2.18.1`, `1.22s` load, `197.1 ms/image`) — no GPU/CUDA required for Streamlit inference.

## 2. Intended Use & Scope
- **Intended Use**: Educational and research-grade plant crop identification (`40` supported crops) and compatible leaf disease screening (`21` conditions across `14` disease-annotated crops).
- **Out-of-Scope**: Clinical/agronomic diagnosis, seed disease diagnosis, automated crop insurance/regulatory decisions, or universal open-world species recognition.

## 3. Supported Categories
- **40 Species**: `Almond`, `Aloe Vera`, `Apple`, `Banana`, `Bell Pepper`, `Blueberry`, `Cassava`, `Cherry`, `Chilli`, `Cocoa`, `Coconut`, `Coffee`, `Cucumber`, `Frangipani`, `Grape`, `Guava`, `Maize`, `Mango`, `Moringa`, `Mustard Greens`, `Okra`, `Olive`, `Orange`, `Papaya`, `Peach`, `Pineapple`, `Pomegranate`, `Pomelo`, `Potato`, `Raspberry`, `Sensitive Plant`, `Sorghum`, `Soybean`, `Squash`, `Strawberry`, `Sugarcane`, `Sunflower`, `Tobacco`, `Tomato`, `Wheat`.
- **14 Disease-Annotated Species**: `Apple`, `Bell Pepper`, `Blueberry`, `Cherry`, `Grape`, `Maize`, `Orange`, `Peach`, `Potato`, `Raspberry`, `Soybean`, `Squash`, `Strawberry`, `Tomato`.
- **26 Species-Only Categories**: Disease assessment is explicitly disabled (`CompatibilityResolver` returns `"Disease assessment is unavailable for this plant. The current model supports species identification only."`).

## 4. Quantitative Evaluation (`splits/test.csv`, `N = 7,982`)
- **Overall Species Accuracy**: `91.94%` (`95% CI: [91.36%, 92.57%]`), **Macro F1**: `0.8316`, **Top-3 Accuracy**: `96.97%`.
- **Masked Disease Accuracy (`N = 5,758`)**: `94.67%` (`94.76%` compatibility-resolved), **Macro F1**: `0.9024`.
- **Joint Accuracy (`N = 5,758`)**: `93.54%`.
- **Per-Source Test Species Accuracy**: PlantVillage (`5,432`): `99.48%` | User-30 (`2,224`): `75.90%` | PlantDoc (`326`): `75.77%`.
- **Protected Benchmarks**: `protected_v1_test` (`8,145`): `99.37%` species / `96.49%` joint; `protected_plantdoc_test` (`236`): `73.73%` species (vs V1 `51.27%`).

## 5. Calibration & OOD Limitations
- **Temperature Scaling (`splits/val.csv`)**: `T_species = 1.3056` (ECE `0.01591 -> 0.00680`), `T_disease = 1.3498` (ECE `0.01561 -> 0.00548`).
- **Frozen Acceptance Thresholds**: `max_confidence >= 0.70` and `margin >= 0.15` -> `98.11%` accepted species accuracy at `88.05%` coverage (`86.38%` end-to-end correct on `test.csv`).
- **Corrected OOD Test (`N = 720`, excluding 200 supported `Sunflower` images)**: `87.5%` overall rejection (`95.4%` non-plant, `70.0%` seeds, `69.5%` `flower_tulips`), `Energy AUROC = 0.9728`.
- **Weak Species**: `Almond` (`44.44%`), `Chilli` (`57.33%`), `Mango` (`60.27%`), `Tobacco` (`60.56%`), `Pomelo` (`79.49%`) due to heterogeneous whole-tree/fruit/leaf web photos.
- **Responsible Use**: Always require clear single-leaf photos for disease screening; never treat calibrated softmax scores as guaranteed probabilities of field correctness.
