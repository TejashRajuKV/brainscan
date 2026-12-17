# Experiment E01 — Kaggle Orientation-Invariant Duplicate & Leakage Audit Report

> **Research prototype — not for clinical use.** All figures below were computed directly from the Kaggle Brain Tumor MRI dataset via `src/data/inventory.py` and `src/data/deduplication.py`.

- **Python / Environment:** Python `3.11.15`, NumPy `1.26.4`, git `9efaca3`
- **Primary Orientation-Invariant Criterion (`T = 4`):** Exact file SHA-256 OR exact decoded 256×256 grayscale SHA-256 OR 64-bit pHash Hamming distance ≤ `4` across **upright, horizontal-flip, vertical-flip, and 180°-rotated** orientations.

## 1. Verified Kaggle Dataset Counts & Quality Audit

- **Kaggle Brain Tumor MRI (Nickparvar v2):** `7200` images (`Training=5600`, `Testing=1600`). Corrupt: `0`. Unique dimensions: `447`. Quality flags: `{'ok': 7200}`.

## 2. Official Split Cross-Leakage: Upright vs Orientation-Invariant

- **Upright-only (`T = 4`):** `4769` groups, **713 / 1,600 (44.56%)** official `Testing` images match `Training`.
- **Orientation-invariant (`T = 4`, including H-Flip/V-Flip/Rot180):** **2858** unique clusters (`1655` duplicate clusters covering `5997` images, `4342` redundant copies), with **1242 / 1,600 (77.62%)** official `Testing` images leaked from `Training`!

### pHash Threshold Sensitivity (Upright & Orientation-Invariant)

| Dataset | Method | Threshold | Unique Groups | Dup Clusters | Images in Clusters | Redundant Images | Cross-Split Clusters | Test w/ Train Twin (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kaggle | exact_file_sha256 | 0 | 7013 | 153 | 340 | 187 | 0 | 0 (0.00%) |
| kaggle | exact_file_or_decoded_sha256 | 0 | 6878 | 277 | 599 | 322 | 111 | 114 (7.12%) |
| kaggle | phash_T2_plus_exact | 2 | 5636 | 732 | 2296 | 1564 | 358 | 510 (31.88%) |
| kaggle | phash_T4_plus_exact | 4 | 4769 | 1102 | 3533 | 2431 | 511 | 713 (44.56%) |
| kaggle | phash_T6_plus_exact | 6 | 3412 | 1230 | 5018 | 3788 | 614 | 1036 (64.75%) |
| kaggle | phash_T8_plus_exact | 8 | 1872 | 819 | 6147 | 5328 | 462 | 1296 (81.00%) |
| kaggle | phash_T10_plus_exact | 10 | 719 | 356 | 6837 | 6481 | 207 | 1452 (90.75%) |
| kaggle | orient_phash_T2_plus_exact | 2 | 3533 | 1963 | 5630 | 3667 | 764 | 1128 (70.50%) |
| kaggle | orient_phash_T4_plus_exact | 4 | 2858 | 1655 | 5997 | 4342 | 746 | 1242 (77.62%) |
| kaggle | orient_phash_T6_plus_exact | 6 | 1795 | 1076 | 6481 | 5405 | 547 | 1375 (85.94%) |
| kaggle | orient_phash_T8_plus_exact | 8 | 761 | 430 | 6869 | 6439 | 226 | 1483 (92.69%) |
| kaggle | orient_phash_T10_plus_exact | 10 | 277 | 139 | 7062 | 6923 | 80 | 1546 (96.62%) |

### Official Kaggle Cross-Split Leakage by Class (Orientation-Invariant T = 4)

| Class | Testing Total | Testing w/ Training Twin | % Leaked | Training w/ Testing Twin |
|---|---:|---:|---:|---:|
| glioma | 400 | 176 | 44.00% | 363 |
| meningioma | 400 | 323 | 80.75% | 551 |
| notumor | 400 | 400 | 100.00% | 1020 |
| pituitary | 400 | 343 | 85.75% | 654 |
| ALL | 1600 | 1242 | 77.62% | 2588 |

## 3. Within-Kaggle Label Conflicts & Unique Leak-Free Split

- **Label-conflict duplicate clusters at orientation-invariant T = 4:** `33` clusters (saved to `data/manifests/label_conflicts.csv`).
- Using orientation-invariant normalized Pearson correlation (`r >= 0.90`), `src/data/kaggle_clean.py` removes verified cross-class duplicate clusters and freezes `data/manifests/splits_kaggle_unique_clean.csv` (1 canonical image per unique cluster -> 0% upright/flip/rot180 leakage across train/val/test).

## 4. Limitations & Notes

- Deduplicating Kaggle removes detectable exact, resized, flipped, and 180°-rotated duplicates, **not** unknown patient-level slice adjacency (Kaggle provides no `patient_id`).
- Generated figures: `results/figures/eda_class_distribution.png`, `results/figures/eda_image_dimensions_and_intensity.png`, `results/figures/e01_phash_threshold_sweep.png`, `results/figures/e01_kaggle_cross_split_leakage.png`, `results/figures/e01_duplicate_examples.png`
