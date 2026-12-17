# Dataset & Audit Documentation (`BrainScan AI — Kaggle`)

> **Research prototype — not for clinical use.** Every count, hash, and metric below comes directly from files generated in `data/manifests/` and `results/tables/`.

## 1. Dataset Card — Kaggle Brain Tumor MRI Dataset (Nickparvar v2)
- **Source & Licence:** `Kaggle_Dataset/` (`CC BY 4.0`, verified Version 2)
- **Verified Counts:** `7,200` images (`Training: 5,600`, `Testing: 1,600`; `0` corrupt, `7,200` quality `ok`).
- **Class Distribution (Raw):** `1,400` `Training` and `400` `Testing` per class across `glioma` (`0`), `meningioma` (`1`), `notumor` (`2`), `pituitary` (`3`).
- **Heterogeneity Caveats:** `447` unique `(width, height)` pairs and mixed color modes (`RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`), plus heavy pre-augmented horizontal flips, vertical flips, and 180° rotations across splits.

## 2. Manifest Schema (`data/manifests/dataset_manifest.csv` & `inventory_details.csv`)
`dataset_manifest.csv` (`7,200` Kaggle rows):
`image_id, dataset, path, label, label_id, orig_split, patient_id, group_id, width, height, sha256, phash, dhash, is_corrupt, mask_path`
`inventory_details.csv` adds `decoded_sha256`, `phash_hflip`, `phash_vflip`, `phash_rot180`, `mode`, `file_size`, `quality_flags`.

- Kaggle `group_id`: `kaggle_grp_<id>` from union-find connected components combining exact file SHA-256, exact decoded `256x256` grayscale SHA-256, and orientation-invariant pHash Hamming distance ≤ `4` across `{upright, hflip, vflip, rot180}` (`2,858` unique groups).

## 3. Experiment E01 — Orientation-Invariant Duplicate & Leakage Audit Summary
Full tables are in `results/tables/e01_*.csv` and [leakage_report.md](../experiments/leakage/leakage_report.md).

- **Upright-only (`T = 4`):** `4,769` groups, `713 / 1,600 (44.56%)` official `Testing` images matched `Training` (missing flipped/rotated copies).
- **Orientation-invariant (`T = 4`, including H-Flip/V-Flip/Rot180):** **`2,858` unique clusters** (`1,655` duplicate clusters, `5,997` images in clusters, `4,342` redundant copies), with **`1,242 / 1,600 (77.62%)`** of official `Testing` images leaked from `Training`:
  - `glioma`: `176 / 400` (`44.00%`)
  - `meningioma`: `323 / 400` (`80.75%`)
  - `notumor`: **`400 / 400` (`100.00%`)**
  - `pituitary`: `343 / 400` (`85.75%`)
- **Cross-Class Duplicates Removed (`src/data/kaggle_clean.py`):** `32` verified duplicate images across `8` clusters (orientation-invariant Pearson `r >= 0.90`) are recorded in `data/manifests/kaggle_cross_class_removed.csv`.

## 4. Frozen Splits & Verification Hashes
- Primary 100% leak-free benchmark ([splits_kaggle_clean_hashes.json](../data/manifests/splits_kaggle_clean_hashes.json)):
  - `splits_kaggle_unique_clean.csv`: **1 canonical highest-resolution scan per unique cluster** after removing cross-class duplicates (**`2,850` unique images**: `2,035` train / `407` val / `408` test; `glioma: 1,150`, `meningioma: 740`, `notumor: 318`, `pituitary: 642`). Verified **0** upright, **0** H-Flip, **0** V-Flip, and **0** Rot180 `pHash <= 4` pairs anywhere in the split.
  - `splits_kaggle_grouped_clean.csv`: full cluster-grouped split (`7,168` images: `5,120 / 1,024 / 1,024`) with 0 orientation-invariant group overlap across partitions.
- Standard E01 audit splits (SHA-256 in [splits_hashes.json](../data/manifests/splits_hashes.json)): `splits_kaggle_grouped.csv`, `splits_kaggle_imagelevel.csv`, and `splits_kaggle_official.csv` (`358` non-leaked official testing images remaining; `0` surviving `notumor`).

## 5. Limitations
- Deduplicating Kaggle removes detectable exact, resized, flipped, and 180°-rotated duplicates, **not** unknown patient-level slice adjacency (Kaggle provides no `patient_id`).
- Images are 2D MRI slices with no independent clinical label verification or external hospital cohort validation.
- All outputs are for research and educational benchmarking only.
