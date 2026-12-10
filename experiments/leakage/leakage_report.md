# Experiment E01 — Duplicate & Leakage Audit Report

> **Research prototype — not for clinical use.** All figures below were computed directly from the downloaded datasets via `src/data/inventory.py` and `src/data/deduplication.py`.

- **Python / Environment:** Python `3.11.15`, NumPy `1.26.4`, git `unknown`
- **Primary Near-Duplicate Criterion:** Exact file SHA-256 OR exact decoded 256×256 grayscale SHA-256 OR 64-bit pHash Hamming distance ≤ `4` (union-find connected components; selected after sweeping `T ∈ {2, 4, 6, 8, 10}` because `T=6` causes transitive chaining up to cluster size 182 with 64 label conflicts).

## 1. Verified Dataset Counts & Quality Audit

- **Figshare (Cheng):** `3064` slices across `233` unique patients (`meningioma=708`, `glioma=1426`, `pituitary=930`). Corrupt: `0`. Quality flags: `{'ok': 3064}`.
- **Kaggle Brain Tumor MRI (Nickparvar v2):** `7200` images (`Training=5600`, `Testing=1600`). Corrupt: `0`. Unique dimensions: `447`. Quality flags: `{'ok': 7200}`.

## 2. Kaggle Official Split Cross-Leakage & pHash Sensitivity Sweep

At primary threshold **T = 4**, Kaggle contains **1102** duplicate clusters covering **3533** images (**2431** redundant images; **4769** unique groups from 7,200 images; max cluster size **28**).
Crucially, **511** duplicate clusters span the official `Training` and `Testing` folders: **713 / 1600 (44.56%)** of official `Testing` images have at least one duplicate or near-duplicate twin in `Training`.

### pHash Threshold Sensitivity (Kaggle & Figshare)

| Dataset | Method | Threshold | Unique Groups | Dup Clusters | Images in Clusters | Redundant Images | Cross-Split Clusters | Test w/ Train Twin (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kaggle | exact_file_sha256 | 0 | 7013 | 153 | 340 | 187 | 0 | 0 (0.00%) |
| kaggle | exact_file_or_decoded_sha256 | 0 | 6878 | 277 | 599 | 322 | 111 | 114 (7.12%) |
| kaggle | phash_T2_plus_exact | 2 | 5636 | 732 | 2296 | 1564 | 358 | 510 (31.88%) |
| kaggle | phash_T4_plus_exact | 4 | 4769 | 1102 | 3533 | 2431 | 511 | 713 (44.56%) |
| kaggle | phash_T6_plus_exact | 6 | 3412 | 1230 | 5018 | 3788 | 614 | 1036 (64.75%) |
| kaggle | phash_T8_plus_exact | 8 | 1872 | 819 | 6147 | 5328 | 462 | 1296 (81.00%) |
| kaggle | phash_T10_plus_exact | 10 | 719 | 356 | 6837 | 6481 | 207 | 1452 (90.75%) |
| figshare | exact_file_or_decoded_sha256 | 0 | 3064 | 0 | 0 | 0 | - | - |
| figshare | phash_T2_plus_exact | 2 | 2899 | 129 | 294 | 165 | - | - |
| figshare | phash_T4_plus_exact | 4 | 2444 | 376 | 996 | 620 | - | - |
| figshare | phash_T6_plus_exact | 6 | 1669 | 484 | 1879 | 1395 | - | - |
| figshare | phash_T8_plus_exact | 8 | 765 | 294 | 2593 | 2299 | - | - |
| figshare | phash_T10_plus_exact | 10 | 183 | 76 | 2957 | 2881 | - | - |

### Official Kaggle Cross-Split Leakage by Class (T = 4)

| Class | Testing Total | Testing w/ Training Twin | % Leaked | Training w/ Testing Twin |
|---|---:|---:|---:|---:|
| glioma | 400 | 83 | 20.75% | 134 |
| meningioma | 400 | 179 | 44.75% | 221 |
| notumor | 400 | 353 | 88.25% | 757 |
| pituitary | 400 | 98 | 24.50% | 171 |
| ALL | 1600 | 713 | 44.56% | 1283 |

## 3. Cross-Dataset Overlap (Kaggle v2 vs Figshare)

At **T = 4** (plus exact decoded hash), **1827** unique Kaggle images match **1873** unique Figshare slices (**2752** pairs total). Therefore, Kaggle and Figshare are **not independent**.

| Method | Threshold | Matching Pairs | Unique Kaggle Images | Unique Figshare Slices |
|---|---:|---:|---:|---:|
| exact_decoded_sha256 | 0 | 0 | 0 | 0 |
| phash_T2_plus_exact | 2 | 1987 | 1774 | 1772 |
| phash_T4_plus_exact | 4 | 2752 | 1827 | 1873 |
| phash_T6_plus_exact | 6 | 4416 | 1995 | 2095 |
| phash_T8_plus_exact | 8 | 9121 | 2571 | 2509 |
| phash_T10_plus_exact | 10 | 24145 | 3880 | 2855 |

## 4. Figshare Within-Dataset Clusters & Label Conflicts

- **Figshare within-dataset duplicates at T = 4:** `376` clusters (`996` slices), of which `39` clusters (`172` slices) span multiple `patient_id`s (adjacent/similar anatomical slices across patients — Figshare splits remain grouped by `patient_id`).
- **Label conflicts detected (across Kaggle within, Figshare within, and Kaggle-vs-Figshare at T = 4):** `89` entries (saved to `data/manifests/label_conflicts.csv`).

## 5. Limitations & Notes

- Deduplicating Kaggle removes detectable exact/near-duplicate leakage, **not** unknown patient-level overlap (Kaggle has no patient IDs).
- Generated figures: `results/figures/eda_class_distribution.png`, `results/figures/eda_image_dimensions_and_intensity.png`, `results/figures/e01_phash_threshold_sweep.png`, `results/figures/e01_kaggle_cross_split_leakage.png`, `results/figures/e01_duplicate_examples.png`
