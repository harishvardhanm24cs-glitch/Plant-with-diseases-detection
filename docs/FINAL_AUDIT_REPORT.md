# Final Independent Audit & Devil's Advocate Report (Updated Post-Training)

**Audit Date**: 2026-12-08  
**Auditor Role**: Independent Senior AI Engineer, QA Auditor & Internship Project Evaluator  
**Governance Basis**: `AGENTS.md`, `PROJECT_PLAN.md`

---

## 1. Final Completion Classification

- **Project 1 — ConnectTel Customer Churn**: **`COMPLETE`** (`CH-01`–`CH-18` all `PASS`)
- **Project 2 — PlantHealth AI**: **`COMPLETE`** (`CV-01`–`CV-21` all `PASS`; `CV-TGT-01` & `CV-TGT-02` both `PASS`)
- **Overall Repository Classification**: **`COMPLETE`**

---

## 2. Actual Measured Model Performance

### ConnectTel Held-Out Test Set (`N = 1,409`, `374` positive churners)
| Model | Threshold | Test ROC-AUC | Accuracy | Precision | Recall | F1 | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---|
| LogisticRegression | 0.500 | 0.8417 | 0.7999 | 0.6586 | 0.5107 | 0.5753 | 936 / 99 / 183 / 191 |
| RandomForest | 0.500 | 0.8436 | 0.7502 | 0.5192 | 0.7941 | 0.6279 | 760 / 275 / 77 / 297 |
| **XGBoost *(Selected)*** | **0.3190** | **0.8477** | 0.7715 | 0.5508 | **0.7540** | **0.6366** | 805 / 230 / 92 / 282 |

### PlantHealth AI Held-Out Test Set (`splits/test.csv`, `N = 8,145`, `38` classes)
| Model | Target | Held-Out Test Accuracy | Macro F1 | Weighted F1 | Target Met? |
|---|---|---:|---:|---:|---|
| **Custom CNN** (`custom_cnn_best.keras`) | > 70% | **95.52%** (`0.9552`) | 0.9344 | 0.9560 | **YES (`PASS`)** |
| **ResNet50** (`resnet50_best.keras`, Stage 2) | > 90% | **98.33%** (`0.9833`) | 0.9807 | 0.9833 | **YES (`PASS`)** |

- **Deployment H5**: `models/plantdiseasemodel.h5` (`92.44 MB`, `SHA256=fd2bc6b79d7db4f7f6266537d329715b5fedefd42d1967f1453bbca5e4d79e72`), fresh-process reload verified.
- **10 Seeded Random Test Images** (`SEED=42`, unfiltered): `10/10` correct.

---

## 3. Phase 9A Reconciliations & Disclosures
- **Custom CNN History & Validation/Test Reconciliation**: `reports/custom_cnn_history.json` (13 epochs, `274.73 min`, Epoch 9 best `val_accuracy = 0.9556`, `val_loss = 0.1352`) and `reports/04_custom_cnn_history.png` are present and verified. The earlier `0.7882` figure was a stale Epoch 2 snapshot; independent evaluation of `models/custom_cnn_best.keras` (`SHA256=a0b63a6f89a93ead6b8abf03436f94e98c05533896f03ed2fe09801c6792a046`) confirms `val.csv` `0.9556` vs `test.csv` `0.9552` ($N=8,145$ each).
- **ResNet50 Metric Reconciliation**: `final_evaluation_summary.json`, `resnet50_classification_report.csv`, and `Evaluation_Report.pdf` all confirm `0.9833` held-out test accuracy (`0.9807` macro F1, `0.9833` weighted F1).
- **Original 7-page PDF**: `selected-internship-projects-internship-projects-2026-11-13.pdf` (pp. 1–7) was audited directly via the conversation artifact store (`docs/source/` remains empty).
