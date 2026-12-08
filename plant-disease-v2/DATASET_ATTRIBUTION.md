# PlantHealth AI V2 — Dataset Provenance & Licensing Attribution

## 1. Datasets Used for Training & Evaluation

| Dataset | Role in V2 | Image Count (Valid) | Source / URL | License | Redistribution Status |
|---|---|---:|---|---|---|
| **PlantVillage (Color)** | Leaf species + disease supervision (14 species, 38 classes) | 54,305 | Kaggle `abdallahalidev/plantvillage-dataset` | `CC0 1.0` (Public Domain) | Authorized for redistribution |
| **PlantDoc-Dataset** | Real-world field leaf species + disease supervision (13 species, 28/27 classes) | 2,572 | `https://github.com/pratikkayal/PlantDoc-Dataset` | `CC-BY-4.0` (Attribution required) | Authorized with attribution |
| **User-Supplied 30-Species Folders** | Species-only supervision (30 crops; 26 new + 4 overlapping) | 15,715 | Local user workspace (`d:/intern project/<species>/`) | **Unspecified / User-supplied** | **Excluded from public release ZIP** (local research/demo only) |
| **TensorFlow Flowers (`flower_photos`)** | Unknown plant species OOD calibration (`daisy`, `dandelion`, `roses`) & OOD test (`tulips`) + `sunflowers` check | 3,670 raw (650 OOD sampled + 200 sunflower check) | `https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz` | `CC-BY-2.0` | Excluded from release ZIP (reconstructible via URL) |
| **Imagenette2-160** | Non-plant object & animal OOD calibration (450) & OOD test (500) | 950 sampled (`val/`) | `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz` | ImageNet research / FastAI | Excluded from release ZIP (reconstructible via URL) |
| **Wikimedia Commons Seeds** | Seed OOD calibration (`rice`, `wheat`: 11) & OOD test (`corn`, `soybean`: 20) | 31 | `https://commons.wikimedia.org/` (recorded in `seeds_manifest.json`) | `CC0` / `CC-BY` / `Public Domain` | Excluded from release ZIP (reconstructible via manifest) |
| **ImageNet Pretrained Weights** | Backbone initialization (`EfficientNetB0`) | — | Keras Applications (`efficientnetb0_notop.h5`) | Apache 2.0 (Keras / TF) | Trained weights (`planthealth_v2_best.keras`) included for local research/demo |

## 2. Redistribution & Release Classification
- **Release Classification**: **Local Research & Controlled Demonstration Use Only**.
- **Exclusion Rule**: Because the 15,715 user-supplied 30-species images lack explicit open-redistribution licensing metadata, **no raw user-supplied datasets** (and no large raw ImageNet/OOD archives) are bundled inside `submission/PlantHealth_AI_V2.zip`.
- **Reproducibility**: Full training partitions can be reconstructed deterministically from `data/unified_manifest.csv` and `splits/*.csv` using the source URLs above and `src/prepare_dataset.py` / `src/prepare_ood_splits.py`.
