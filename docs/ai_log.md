# AI assistance log

## 2026-12-07

Scaffolded the repository from the project specification, created initial YAML configs and added config loading, random seeding, pytest checks, and the React/Vite landing and workspace pages.

## 2026-12-09 — Kaggle Audit, Frozen Splits & Custom CNN

- **Scope:** Data Engineering, Leakage Audit (E01), Frozen Splits, Preprocessing, and Custom CNN baseline.
- **Environment Setup:** Python `3.11.15` `.venv` with `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4` (macOS Intel `x86_64`, `mps=True`, `cuda=False`).
- **Verification:**
  - `python -m src.data.inventory --config configs/audit.yaml`: `7,200` Kaggle images inventoried (`0` corrupt).
  - `python -m src.data.deduplication --config configs/audit.yaml`: swept `T ∈ {2, 4, 6, 8, 10}`, selected primary `T=4` (`44.56%` official Kaggle test leakage, `26` label-conflict groups), and generated EDA/E01 figures.
  - `python -m src.data.splitting --config configs/audit.yaml`: froze Kaggle grouped, image-level, and official-clean splits (`splits_hashes.json`).
  - `python -m src.data.preprocessing --config configs/cnn.yaml`: cached `224x224` float16 `.npy` arrays and computed train-only `norm_stats.json`.

## 2026-12-14 — 100% Kaggle Refactor, Orientation-Invariant Leakage Fix, 7-Model Benchmark & MedCAM XAI

- **Orientation-invariant duplicate removal:** Upgraded inventory & E01 deduplication (`src/data/inventory.py`, `src/data/deduplication.py`) to detect H-Flip, V-Flip, and 180°-rotation twins alongside upright duplicates (`T=4`), revealing `1,242 / 1,600 (77.62%)` official Kaggle test leakage (`100%` in `notumor`) across `2,858` unique clusters.
- **Unique leak-free split & cross-class cleanup:** Removed `32` verified cross-class duplicate images (`8` clusters) and froze `splits_kaggle_unique_clean.csv` (`2,850` canonical unique scans: `2,035 / 407 / 408`) verified with `0` upright, H-Flip, V-Flip, or Rot180 `pHash <= 4` pairs across splits, paired with training-only inverse-frequency class weights.
- **Models & XAI:** Added unified Kaggle benchmark (`cnn`, `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`) with `medcam==0.1.22` overlays (`src/explainability/medcam_xai.py`) and Colab GPU notebook (`notebooks/03_kaggle_models_colab.ipynb`).
- **Scope cleanup:** Removed all non-Kaggle dataset files and references so the repository is strictly Kaggle-only.
