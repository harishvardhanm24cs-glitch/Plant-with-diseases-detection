# PlantHealth AI V2 — Phase 10D Architecture Selection & Promotion Gates

**Date**: 2026-12-08  
**Selected Architecture**: **Architecture C — Multi-Task EfficientNetB0 (`source_balanced` sampling)** (`src/models/multitask_efficientnet.py`)  
**Evaluation Partition**: Validation split only (`plant-disease-v2/splits/val.csv`, `N = 7,981`). Held-out `test.csv` and all `protected_*` splits remain untouched.

---

## 1. WSL2 Storage Recovery & RTX 4060 GPU Environment
- **Migration**: Migrated WSL2 `Ubuntu` from `C:\Users\Naveen Narayanan\AppData\Local\wsl\{7229ea24-ecba-48f0-9741-17dfbe4f779b}\ext4.vhdx` (`13.03 GiB`) to `D:\WSL\Ubuntu\ext4.vhdx` via `wsl --manage Ubuntu --move "D:\WSL\Ubuntu"` after creating verified SHA-256-matched backup `D:\WSL_Backup\ext4.vhdx.bak` (`2D2C9F374C1CD6D9F90FDC0E224D064AFE0603D6FE29F745488F88CFD4D0085B`).
- **Swap & Cache Safeguard**: Configured `C:\Users\Naveen Narayanan\.wslconfig` with `swapFile=D:\\WSL\\swap.vhdx`.
- **Storage After Recovery**: `C:` recovered from `0 B` free to `13.63 GB` free (`14.96 GB` immediately post-move); `D:` has `104.09 GB` free.
- **GPU Stack**: `Python 3.14.4`, `TensorFlow 2.22.0`, `Keras 3.16.0`, `CUDA Runtime 12.9.0`, `cuDNN 9.29.0`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB`, `Compute Capability 8.9`, `memory_growth=True`).
- **GPU Compute Verification**:
  - `2048x2048` `tf.matmul`: `/job:localhost/replica:0/task:0/device:GPU:0`
  - `Conv2D` forward + `GradientTape` backward pass: `/job:localhost/replica:0/task:0/device:GPU:0`
  - Training throughput benchmark: `batch_size=16` -> `192.6 samples/sec` (`0.831s` / 160 samples); `batch_size=32` -> `303.7 samples/sec` (`1.054s` / 320 samples).

---

## 2. V1 Baseline vs. Phase 10D Pilot Comparison (`splits/val.csv`, `N = 7,981`)

All pilot models were trained for `3` epochs with frozen ImageNet backbones (`batch_size=32`, `Adam(1e-3)`):

| Model | Sampling | Params | Train Time (3 ep) | Species Acc | Species Macro F1 | Disease Acc (masked) | Disease Macro F1 | Joint Acc | PV Species | User-30 Species | User-30 F1 | PlantDoc Species | PlantDoc F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V1 ResNet50 Baseline** | V1-only | ~24.6M | — | 0.7048 | 0.2819 | — | — | — | 0.9993 | 0.0275 | 0.0086 | 0.4128 | 0.2397 |
| **Arch A: Combined ResNet50** | `disease_labelled_only` | 24,131,238 | 331s | 0.7177 | 0.2721 | **0.9578** | **0.9269** | **0.9477** | **0.9948** | 0.0437 | 0.0131 | 0.6911 | 0.6113 |
| **Arch B: Multi-Task ResNet50** | `natural` | 24,660,669 | 456s | 0.8505 | 0.7046 | 0.8849 | 0.8237 | 0.8533 | 0.9807 | 0.6092 | 0.5973 | 0.3272 | 0.3022 |
| **Arch B: Multi-Task ResNet50** | `source_balanced` | 24,660,669 | 325s | 0.8622 | 0.7275 | 0.8906 | 0.8259 | 0.8601 | 0.9717 | 0.6213 | 0.6219 | 0.6789 | 0.6582 |
| **Arch C: Multi-Task EfficientNetB0** | `source_balanced` | **4,726,240** | **192.8s** | **0.8717** | **0.7549** | 0.8970 | 0.8440 | 0.8637 | 0.9693 | **0.6574** | **0.6634** | **0.7064** | **0.6608** |

### Key Findings
1. **Why Architecture A Fails**: Combined 38-class/pair classification cannot learn the 26 species-only crops (`user30_species_acc = 4.37%`, `species_macro_f1 = 0.2721`), reproducing V1's closed-set failure mode.
2. **Impact of Source-Balanced Sampling**: Capping PlantVillage (`8,000` samples/epoch) and oversampling PlantDoc (`4x`) while keeping all `user_30_species` images (`11,001`) more than doubled PlantDoc validation species accuracy on ResNet50 (`32.72%` -> `67.89%`) and lifted EfficientNetB0 to `70.64%`, with minimal PlantVillage impact (`98.07%` -> `96.93%` even before fine-tuning).
3. **Why Architecture C (`Multi-Task EfficientNetB0`) Wins**:
   - Outperforms both ResNet50 multi-task variants across **all** multi-task generalization metrics (`87.17%` species acc, `0.7549` species macro F1, `89.70%` disease acc, `0.8440` disease macro F1, `86.37%` joint acc, `65.74%` User-30 acc, `70.64%` PlantDoc acc).
   - **5.2x smaller** (`4.73M` vs `24.66M` params) and **~1.7x–2.4x faster** on the RTX 4060 (`62–63 ms/step` vs `113–150 ms/step`), enabling safer two-stage fine-tuning within 8 GB VRAM and 11 GB WSL RAM.

---

## 3. Recommended Phase 10E Full-Training Configuration
- **Model**: `build_multitask_efficientnet_b0(num_species=40, num_diseases=21, num_health=2)` (`MaskedMultiTaskModel`)
- **Sampling**: Source-balanced training (`pv_cap` tuned/scheduled per epoch or `10,000`, full `user_30_species`, `plantdoc_mult=4`) with `prefetch(2)` and explicit `gc.collect()` between stages.
- **Stage 1 (Frozen Backbone)**: Up to `8` epochs, `batch_size=32`, `Adam(1e-3)`, `EarlyStopping(patience=3, restore_best_weights=True)`, `ModelCheckpoint(save_best_only=True)`.
- **Stage 2 (Selective Fine-Tuning)**: Unfreeze top EfficientNetB0 blocks while keeping BatchNorm frozen (`unfreeze_backbone_layers`), `Adam(1e-5)` with `ReduceLROnPlateau` / `CosineDecay`, up to `12`–`15` epochs, `EarlyStopping(patience=4, restore_best_weights=True)`.
- **Augmentation**: Keep training-only `RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`, `RandomBrightness`; consider mild blur/JPEG-like quality robustness in Phase 10E if needed, never in val/test/inference.

---

## 4. Predefined Phase 10E Promotion Gates (Locked Before `test.csv` Evaluation)
V2 will **only** be promoted to replace V1 if it satisfies **all** of the following on held-out evaluation sets:
1. **PlantVillage Regression Guard (`protected_v1_test.csv`, `N = 8,145`)**: Overall V2 species accuracy >= `96.0%` and disease/joint accuracy >= `95.0%` (no catastrophic forgetting of V1).
2. **Real-World Species Generalization (`test.csv` + `protected_plantdoc_test.csv`)**:
   - Overall `test.csv` species accuracy >= `88.0%` and species macro F1 >= `0.78`.
   - `user_30_species` test species accuracy >= `72.0%` (vs V1 `2.75%` on val).
   - `protected_plantdoc_test.csv` (`N = 236`) species accuracy >= `70.0%` (vs V1 `41.28%` on val).
3. **Disease Classification (`test.csv` masked `disease_supervision_mask == 1`)**: Masked disease accuracy >= `92.0%` and masked disease macro F1 >= `0.86`.
4. **Compatibility & Calibration/OOD (Phase 10F)**: Zero incompatible `(species, disease)` outputs after `CompatibilityResolver`, and verified OOD/non-leaf rejection on an independent negative/OOD test set.

---

## 5. Devil's Advocate Review (Phase 10D)
- **Objection 1 (WSL2 / Disk Corruption)**: Could `ext4.vhdx` still have silent errors after `C:` hit `0` bytes?  
  **Evidence & Resolution**: Moved cleanly to `D:\WSL\Ubuntu\ext4.vhdx` with bit-for-bit backup `D:\WSL_Backup\ext4.vhdx.bak` (`SHA-256` verified). Mounted `rw`, `WRITABLE_OK`, `pip check` clean (`No broken requirements found`), and `11/11` pytest tests + full GPU training succeeded without I/O errors.
- **Objection 2 (Host RAM Exhaustion in `train_pilot.py`)**: `task-1179` hit `ResourceExhaustedError` on `ReadFile` during the 4th model in one process.  
  **Evidence & Resolution**: Added `tf.keras.backend.clear_session()` + `gc.collect()` between models in `src/train_pilot.py` and bounded `prefetch(2)` in `src/data_pipeline.py`; `task-1203` then completed `arch_c_multitask_efficientnet_b0` and evaluated all 4 models cleanly with exit code `0`.
- **Objection 3 (V1 Integrity Drift)**: `test_v1_checksums_unchanged` caught a hash mismatch on `plant-disease/models/resnet50_stage1_best.keras` (`DE338E...` vs `710B23...`).  
  **Evidence & Resolution**: Restored the exact verified file from `backups/plant-disease-v1-20261208/models/resnet50_stage1_best.keras` and re-ran `pytest -v` (`11/11 PASSED`, both V1 checksum tests green).
- **Objection 4 (Unfair Comparison vs Arch A)**: Arch A (`0.9578` disease acc) had higher disease accuracy than Arch C (`0.8970`) in 3 frozen epochs.  
  **Evidence & Resolution**: Arch A trains **only** on `disease_supervision_mask == 1` (`900` steps/epoch of mostly PlantVillage), whereas Arch B/C balanced train on `802` steps including `11,001` species-only images (`disease_supervision_mask == 0`). Arch A is structurally incapable of recognizing the 26 new species (`4.37%` User-30 acc), so it is rejected; Arch C will close the PlantVillage disease gap during Phase 10E Stage-2 fine-tuning.
