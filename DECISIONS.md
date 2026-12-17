# Engineering & Methodology Decisions (`BrainScan AI — Kaggle Edition`)

> **Research prototype — not for clinical use.**

## 1. Environment & Platform Pinning
- **Hardware observed:** MacBook Pro (`MacBookPro16,1`, Intel `x86_64`, 8 cores, 16 GB RAM; `cuda_available: false`, `mps_available: true`).
- **Python & PyTorch selection:** Python `3.11.15` (`.venv` via `uv`) with `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4` (`numpy<2`), `timm==1.0.32`, and `medcam==0.1.22` pinned in [requirements.txt](requirements.txt).

## 2. Kaggle Dataset Verification & Label Mapping
- **Kaggle Brain Tumor MRI (Nickparvar v2):** Verified `7,200` images (`Training: 5,600`, `Testing: 1,600`; `corrupt: 0`; `447` unique resolutions; modes `RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`).
- **Canonical `label_id`:** `glioma: 0`, `meningioma: 1`, `notumor: 2`, `pituitary: 3`.
- **Non-duplication of raw data:** `data/raw/kaggle` symlinks to `Kaggle_Dataset/`, while `224x224` `.npy` caches are git-ignored.

## 3. Orientation-Invariant Duplicate & Leakage Audit (`T = 4`)
- Audited exact raw file `sha256`, exact decoded `256x256` grayscale `sha256`, and 64-bit `imagehash.phash` across **upright, horizontal flip (`H-Flip`), vertical flip (`V-Flip`), and 180° rotation (`Rot180`)** orientations over `T ∈ {2, 4, 6, 8, 10}`.
- **Key finding:** Upright-only `pHash <= 4` flagged `713 / 1,600 (44.56%)` leaked official `Testing` images (`4,769` groups), missing massive H-Flip (`52.7%` test-vs-train in grouped splits), V-Flip, and Rot180 twins. Including H-Flip, V-Flip, and Rot180 at `T = 4` collapses Kaggle's `7,200` images into **`2,858` unique clusters** and reveals **`1,242 / 1,600 (77.62%)`** official `Testing` leakage—including **`400 / 400 (100.00%)`** of official `notumor` testing images (`pituitary: 85.75%`, `meningioma: 80.75%`, `glioma: 44.00%`).

## 4. Cross-Class Duplicate Removal & Zero-Leakage Unique Split
- **Cross-class duplicate cleanup ([src/data/kaggle_clean.py](src/data/kaggle_clean.py)):** Using orientation-invariant normalized grayscale Pearson correlation (`r >= 0.90`), identified and removed **`32` verified cross-class duplicate images (`8` clusters)** recorded in [kaggle_cross_class_removed.csv](data/manifests/kaggle_cross_class_removed.csv).
- **Primary leak-free benchmark ([splits_kaggle_unique_clean.csv](data/manifests/splits_kaggle_unique_clean.csv)):** Selects 1 canonical highest-resolution scan per unique orientation-invariant cluster (`2,850` unique clean scans split `2,035` train / `407` val / `408` test via `StratifiedKFold(n_splits=7, seed=42)`), verified by [test_kaggle_clean_splits.py](tests/test_kaggle_clean_splits.py) to have **0 upright, 0 H-Flip, 0 V-Flip, and 0 Rot180** `pHash <= 4` duplicates across the entire dataset.
- **Training-only class weighting & normalization:** Because `notumor` was heavily over-duplicated in raw Kaggle (`318` unique clusters vs `1,800` raw files), `train_kaggle_models.py` computes inverse-frequency `CrossEntropyLoss` class weights and grayscale mean/std ([norm_stats.json](data/manifests/norm_stats.json)) strictly from `split == "train"` rows.

## 5. Unified 7-Model Kaggle Benchmark & MedCAM XAI
- **Models ([src/models/kaggle_models.py](src/models/kaggle_models.py)):** `cnn` (`CustomCNN`), `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2` (pure-PyTorch KAN + `F.unfold` Dilated Neighborhood Attention in [src/models/medvit_v2.py](src/models/medvit_v2.py)), `mobilenetv4_conv_medium`, and `dinov3_convnext_tiny`.
- **Gated DINOv3 weights:** Pretrained `convnext_tiny.dinov3_lvd1689m` weights require accepting Meta's DINOv3 terms on Hugging Face and authenticating (`huggingface-cli login` or `HF_TOKEN`).
- **MedCAM XAI ([src/explainability/medcam_xai.py](src/explainability/medcam_xai.py)):** Wraps `medcam.inject` across all 7 models (`blocks.3.conv` for CustomCNN, `layer4` for ResNet18, `features.18` for MobileNetV2, `stages.3` for ConvNeXt V2/DINOv3, `last_feature_layer` for MedViT V2, `blocks.4` for MobileNetV4-Conv-Medium).
