# PlantHealth AI V2 — Final Release Report

- **Release Classification**: **`READY_FOR_CONTROLLED_DEMO_WITH_LIMITATIONS`**
- **Original Internship Deliverables**:
  - `submission/ConnectTel_Customer_Churn.zip` — Preserved unchanged (`READY_FOR_SUBMISSION`, `5/5` tests).
  - `submission/PlantHealth_AI.zip` — Preserved unchanged (`READY_FOR_SUBMISSION`, `11/11` tests).
- **V2 Release Deliverable**: `submission/PlantHealth_AI_V2.zip` (standalone portable bundle, `planthealth_v2_best.keras` SHA-256 `432667ff8a22a5d643f0e8331b2202e727fba7cefa38e2191a30eed6d788785b`).
- **Key Verified V2 Metrics**:
  - `test.csv` (`N = 7,982`): Species `91.94%` (`0.8316` macro F1, `96.97%` top-3), Masked Disease (`N = 5,758`) `94.67%` (`0.9024` F1), Joint `93.54%`, Accepted Species `98.11%` at `88.05%` coverage.
  - `protected_v1_test.csv` (`N = 8,145`): `99.37%` species, `96.49%` joint.
  - `protected_plantdoc_test.csv` (`N = 236`): `73.73%` species (vs V1 `51.27%`).
  - Corrected OOD (`N = 720`): `87.5%` rejection (`95.4%` non-plant, `70.0%` seeds, `69.5%` tulips; `0.9728` Energy AUROC).
  - Locked Promotion Gates: **8 / 8 PASSED**.
- **Manual Browser Verification**: Server verified on `http://localhost:8502`; manual browser visual check pending (see `README.md` / Phase 10H report for checklist).
