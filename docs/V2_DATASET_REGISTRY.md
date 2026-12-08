# PlantHealth AI V2 — Dataset Registry

Machine-readable registry: [dataset_registry.json](file:///d:/intern%20project/plant-disease-v2/dataset_registry.json)

## 1. Included & Locally Available / Downloaded Datasets

| Dataset | Publisher | Source URL | Version | License | Permitted Usage | Download Method | Image Count | Species / Diseases | Healthy | Image Types | Label Quality | Limitations | Storage | Status | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **PlantVillage (Color)** | Hughes & Salathé / spMohanty | https://github.com/spMohanty/PlantVillage-Dataset | color (38 classes) | CC0 1.0 | Unrestricted | Local V1 (`plant-disease/data/`) | 54,305 | 14 species / 26 diseases (38 classes) | Yes | Leaf | High (lab) | Uniform lab backgrounds; poor field transfer alone | ~0.8 GB | `AVAILABLE_LOCAL_V1` | **INCLUDED** |
| **User 30-Species Plant Dataset** | User-provided | `d:/intern project/<species>/` | Local snapshot (2026-12-08) | User-supplied | Internal V2 training/eval | Local disk | 15,715 | 30 species / 0 disease labels | Unknown | Leaf / Whole plant / Mixed | Species-only folder labels | No disease/health labels; contains 3 `.webp` files | ~1.2 GB | `AVAILABLE_LOCAL_USER` | **INCLUDED** (species-only) |
| **PlantDoc-Dataset** | Pratik Kayal et al. | https://github.com/pratikkayal/PlantDoc-Dataset | GitHub master | CC-BY-4.0 | Research & commercial w/ attribution | GitHub archive ZIP | 2,573 (2,336 train / 236 test) | 13 species / 17 diseases (28 train, 27 test classes) | Yes | Leaf / Whole plant | Moderate (web-scraped) | Small per-class counts; noisy labels/backgrounds | 938.81 MB zip | `DOWNLOADED_GITHUB` | **INCLUDED** |
| **OOD / Negative Test Set** | Internal V2 QA | Constructed in Phase 10C/10F | V2 OOD suite | Internal QA | Eval only | Local synthesis + holdouts | TBD (10C) | Unsupported / non-leaf | No | Other/unsupported | Verified OOD | Eval-only (never trained) | <50 MB | `PLANNED_PHASE_10C` | **INCLUDED (Eval)** |

## 2. Researched Public Datasets (Deferred / Blocked / Rejected)

| Dataset | Publisher | Official Source | License | Image Count | Image Types | Status | Reason |
|---|---|---|---|---:|---|---|---|
| **PlantWild (V1 / V2)** | Tianqi Wei et al. (UQ) | https://tqwei05.github.io/PlantWild/ / https://huggingface.co/datasets/uqtwei2/PlantWild | CC-BY-NC-ND-4.0 | 18,542 (V1) / 11,488 (V2) | Leaf, Whole plant | `PENDING_USER_PERMISSION` | 2.58 GB (`plantwild.zip`) large download + NC-ND license; requires user confirmation |
| **Plant Pathology 2021 FGVC8** | Cornell / Kaggle | https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8 | Competition / Open Source | ~23,000 | Leaf (Apple) | `BLOCKED_NO_KAGGLE_CREDENTIALS` | No `~/.kaggle/kaggle.json` on host; apple-only |
| **Rice Leaf Disease Samples** | Sethy et al. (Mendeley) | https://data.mendeley.com/datasets/fwcj7stb8r/1 | CC0 / Attribution | 5,932 | Leaf (Rice) | `BLOCKED_MANUAL_OR_KAGGLE` | Mendeley public API returned 400; no Kaggle key |
| **Wheat / Maize / Cotton / Groundnut / Citrus** | Kaggle / Mendeley / Roboflow | Kaggle / Roboflow Universe | Mixed | 1k–15k each | Leaf | `BLOCKED_NO_API_CREDENTIALS` | Requires Kaggle/Roboflow API credentials |
| **Rice Seed Varieties (Zenodo)** | Zenodo | https://zenodo.org | CC-BY-4.0 | 8,640 | Seed (Rice) | `REJECTED_FOR_AUTO_DOWNLOAD` | Multi-GB hyperspectral files; varietal only, no disease labels |
| **Soybean Seeds Classification** | Kaggle / Mendeley | Kaggle | Open Access | ~5,500 | Seed (Soybean) | `DEFERRED` | Physical defect classes only + requires Kaggle key |
| **Naagar/cornseedsdataset** | GitHub Naagar | https://github.com/Naagar/cornseedsdataset | MIT | 0 | None | `REJECTED` | Inspected clone: Jekyll HTML/CSS template, no seed images |
