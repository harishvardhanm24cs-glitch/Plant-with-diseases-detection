# PlantHealth AI V2 — Dataset Coverage & Balance Report

- **Total Valid Images**: `72,592`
- **Canonical Species**: `40` (`14` with disease annotations, `26` species-only)
- **Canonical Disease/Health Conditions**: `21` (`healthy` + `20` diseases)
- **Species-Only Images (Disease Masked = 0)**: `15,715`
- **Disease-Labelled Images (Disease Masked = 1)**: `56,877`
- **Explicitly Healthy Images**: `15,931`

## Split Counts

- `excluded_duplicate_of_protected`: `17`
- `protected_plantdoc_test`: `236`
- `protected_regression_eval`: `150`
- `protected_v1_test`: `8,145`
- `protected_v1_val`: `8,145`
- `quarantined_conflicting_label`: `37`
- `test`: `7,982`
- `train`: `39,899`
- `val`: `7,981`

## Per-Species Disease Coverage

| Species | Total | Disease-Labelled | Species-Only | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| Almond | 450 | 0 | 450 | 319 | 63 | 63 |
| Aloe Vera | 526 | 0 | 526 | 370 | 76 | 75 |
| Apple | 3,443 | 3,443 | 0 | 1,764 | 356 | 356 |
| Banana | 527 | 0 | 527 | 373 | 74 | 75 |
| Bell Pepper | 2,607 | 2,607 | 0 | 1,334 | 268 | 267 |
| Blueberry | 1,617 | 1,617 | 0 | 818 | 163 | 163 |
| Cassava | 512 | 0 | 512 | 359 | 72 | 75 |
| Cherry | 2,471 | 1,963 | 508 | 1,347 | 269 | 269 |
| Chilli | 531 | 0 | 531 | 376 | 75 | 75 |
| Cocoa | 501 | 0 | 501 | 355 | 71 | 70 |
| Coconut | 525 | 0 | 525 | 371 | 74 | 75 |
| Coffee | 511 | 0 | 511 | 359 | 73 | 74 |
| Cucumber | 506 | 0 | 506 | 358 | 73 | 70 |
| Frangipani | 597 | 0 | 597 | 424 | 85 | 83 |
| Grape | 4,195 | 4,195 | 0 | 2,111 | 422 | 422 |
| Guava | 499 | 0 | 499 | 352 | 70 | 72 |
| Maize | 4,785 | 4,227 | 558 | 2,570 | 511 | 514 |
| Mango | 527 | 0 | 527 | 374 | 75 | 73 |
| Moringa | 507 | 0 | 507 | 358 | 72 | 72 |
| Mustard Greens | 592 | 0 | 592 | 419 | 84 | 84 |
| Okra | 524 | 0 | 524 | 371 | 73 | 75 |
| Olive | 522 | 0 | 522 | 370 | 74 | 73 |
| Orange | 5,507 | 5,507 | 0 | 2,748 | 550 | 549 |
| Papaya | 573 | 0 | 573 | 410 | 80 | 78 |
| Peach | 2,768 | 2,768 | 0 | 1,422 | 283 | 285 |
| Pineapple | 501 | 0 | 501 | 351 | 72 | 71 |
| Pomegranate | 513 | 0 | 513 | 363 | 72 | 73 |
| Pomelo | 555 | 0 | 555 | 393 | 79 | 78 |
| Potato | 2,373 | 2,373 | 0 | 1,221 | 245 | 245 |
| Raspberry | 490 | 490 | 0 | 282 | 56 | 56 |
| Sensitive Plant | 506 | 0 | 506 | 357 | 72 | 72 |
| Sorghum | 598 | 0 | 598 | 424 | 85 | 84 |
| Soybean | 5,672 | 5,155 | 517 | 2,938 | 587 | 586 |
| Squash | 1,965 | 1,965 | 0 | 1,006 | 200 | 201 |
| Strawberry | 1,661 | 1,661 | 0 | 851 | 170 | 171 |
| Sugarcane | 503 | 0 | 503 | 354 | 72 | 72 |
| Sunflower | 507 | 0 | 507 | 361 | 70 | 71 |
| Tobacco | 494 | 0 | 494 | 348 | 70 | 71 |
| Tomato | 19,416 | 18,906 | 510 | 9,855 | 1,971 | 1,971 |
| Wheat | 515 | 0 | 515 | 363 | 74 | 73 |