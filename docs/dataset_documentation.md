# Dataset & Audit Documentation (`BrainScan AI`)

> **Research prototype — not for clinical use.** Every count, hash, and metric below comes directly from files generated in `data/manifests/` and `results/tables/`.

## 1. Dataset Cards

### Experiment A — Figshare Brain Tumor Dataset (Cheng)
- **Source & Licence:** `FigShare_Dataset/` (`CC BY 4.0`)
- **Verified Counts:** `3,064` T1-weighted contrast-enhanced slices (`512x512`, mode `I;16` after PNG conversion) from `233` unique `patient_id`s (`0` corrupt, `3,064` quality `ok`).
- **Class Distribution:** `glioma: 1,426` (`label_id=0`), `pituitary: 930` (`label_id=2`), `meningioma: 708` (`label_id=1`).
- **Tumour Masks:** Binary masks (`0` / `255`) extracted for all `3,064` slices into `data/processed/figshare/masks/`.

### Experiment B — Kaggle Brain Tumor MRI Dataset (Nickparvar v2)
- **Source & Licence:** `Kaggle_Dataset/` (`CC BY 4.0`, verified Version 2)
- **Verified Counts:** `7,200` images (`Training: 5,600`, `Testing: 1,600`; `0` corrupt, `7,200` quality `ok`).
- **Class Distribution:** Exactly `1,400` `Training` and `400` `Testing` per class across `glioma` (`0`), `meningioma` (`1`), `notumor` (`2`), `pituitary` (`3`).
- **Heterogeneity Caveats:** `447` unique `(width, height)` pairs and mixed color modes (`RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`), reflecting merged sources (Figshare + SARTAJ + Br35H).

## 2. Manifest Schema (`data/manifests/dataset_manifest.csv`)
Columns (`10,264` total rows):
`image_id, dataset, path, label, label_id, orig_split, patient_id, group_id, width, height, sha256, phash, dhash, is_corrupt, mask_path`

- Figshare `group_id`: `figshare_pid_<patient_id>` (`233` unique groups).
- Kaggle `group_id`: `kaggle_grp_<id>` from union-find connected components combining exact file SHA-256, exact decoded `256x256` grayscale SHA-256, and pHash Hamming distance ≤ `4` (`4,769` unique groups).

## 3. Experiment E01 — Duplicate & Leakage Audit Summary
Full tables are in `results/tables/e01_*.csv` and [leakage_report.md](../experiments/leakage/leakage_report.md).

- **Kaggle Exact File Duplicates:** `153` clusters (`340` images, `187` redundant), `0` spanning `Training` and `Testing`.
- **Kaggle Exact Decoded (`256x256`) Duplicates:** `277` clusters (`599` images, `322` redundant), `111` spanning `Training` and `Testing` (`114 / 1,600 = 7.12%` of official `Testing` images have an exact decoded `Training` twin).
- **Kaggle Near-Duplicates at Primary `T = 4`:** `1,102` clusters (`3,533` images, `2,431` redundant, `4,769` unique groups, max cluster size `28`), with `511` cross-split clusters: **`713 / 1,600 (44.56%)`** of official `Testing` images have a duplicate/near-duplicate twin in `Training`:
  - `glioma`: `83 / 400` (`20.75%`)
  - `meningioma`: `179 / 400` (`44.75%`)
  - `notumor`: `353 / 400` (`88.25%`)
  - `pituitary`: `98 / 400` (`24.50%`)
- **Cross-Dataset Overlap (Kaggle v2 vs Figshare):** At `T = 4`, `1,827` unique Kaggle images match `1,873` unique Figshare slices (`2,752` matching pairs; `4,416` pairs / `1,995` Kaggle / `2,095` Figshare at `T = 6`). **Datasets A and B are not independent.**
- **Label Conflicts (`T = 4`):** `89` entries total in `data/manifests/label_conflicts.csv`.

## 4. Frozen Splits & Verification Hashes
| Split File | Purpose | Fold 0 Counts (Train / Val / Test) | SHA-256 (prefix) |
|---|---|---|---|
| `splits_figshare_patient.csv` | 5-fold patient-grouped CV | `1837 / 614 / 613` | `ab8685647b981f2f` |
| `splits_figshare_patient_demo.csv` | Frozen ~70/15/15 patient split | `2185 / 439 / 440` | `734d8ade6fec587a` |
| `splits_figshare_imagelevel.csv` | E05 control (5-fold ungrouped) | `1838 / 613 / 613` | `1ae2e592ea5539f4` |
| `splits_figshare_imagelevel_demo.csv` | E05 control (70/15/15 ungrouped) | `2188 / 438 / 438` | `5f661ee0bde3a006` |
| `splits_kaggle_grouped.csv` | Pooled duplicate-grouped ~71/14/14 | `5142 / 1029 / 1029` | `2f42ab5f54cc8164` |
| `splits_kaggle_imagelevel.csv` | E05 control (ungrouped) | `5142 / 1029 / 1029` | `58be1588172d160c` |
| `splits_kaggle_official.csv` | Official `Testing` w/ 713 twins removed | `4800 / 800 / 887` | `d10d7eb4f87da050` |

Full SHA-256 digests are stored in [splits_hashes.json](../data/manifests/splits_hashes.json). Note that `splits_kaggle_official.csv` leaves only `47` clean `notumor` test images (`353` of `400` removed), making `splits_kaggle_grouped.csv` the balanced primary benchmark for Kaggle.

### Reviewed Figshare splits

Rechecking Figshare v8 reproduced all 3,064 decoded grayscale hashes, labels, and patient IDs. The pHash sweep at distance ≤4 found 83 direct matches across distinct literal IDs, including 8 at distance 2. Reviewing those image pairs side by side showed many matches driven by similar outlines and acquisition planes. The three strongest affine-aligned matches with a shared ID stem provide evidence that suffixes can distinguish closely related acquisitions. Literal IDs alone had split some of these cases across partitions.

The reviewed split groups Figshare IDs of the form `MR` followed by digits and a final letter by their numeric stem, keeping all other IDs as provided. Eight stems cover 20 literal IDs and 389 slices. This is a conservative grouping rule based on the dataset labels and image pairs. It does not establish patient identity for the underlying cases. The revised CV and demo files are `splits_figshare_patient_reviewed.csv` and `splits_figshare_patient_reviewed_demo.csv`. The tests verify that both literal IDs and reviewed groups stay inside one partition per fold. The original split files remain frozen for reproducibility.

The reviewed manifests were generated with scikit-learn 1.8.0 and seed 42. See [class counts by fold](../results/tables/split_class_counts_reviewed_figshare.csv). The CNN batch runner uses the reviewed CV for Figshare and keeps the original image-level split as the E05 control.

## 5. Limitations
- Deduplicating Kaggle removes detectable exact/near-duplicate leakage, **not** unknown patient-level overlap (Kaggle provides no `patient_id`).
- Both datasets consist of 2D MRI slices with no independent clinical label verification or external hospital cohort validation.
- All outputs are for research and educational benchmarking only.
