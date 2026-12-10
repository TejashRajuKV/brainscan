# BrainScan AI — Data Engineering, Leakage Audit & Custom CNN

> **Research prototype — not for clinical use.** This project is for learning and research only and must never be used for clinical decisions.

## Scope Implemented Here
This repository includes the **Data & ML Engineering deliverables** from the BrainScan AI Project Guide:
- **Phase 0–1 (Data & EDA):** Figshare `.mat` conversion to 16-bit PNGs + binary masks (`src/data/convert_figshare.py`), unified inventory and quality checks (`src/data/inventory.py`), verified [dataset_card.json](data/manifests/dataset_card.json), EDA figures, and [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- **Phase 2 (Experiment E01 — Duplicate & Leakage Audit):** Exact SHA-256, decoded `256x256` grayscale SHA-256, vectorized 64-bit pHash sweep (`T ∈ {2, 4, 6, 8, 10}`), union-find clustering, official Kaggle cross-split leakage, Kaggle-vs-Figshare overlap, label conflict detection (`src/data/deduplication.py`), [leakage_report.md](experiments/leakage/leakage_report.md), and [notebooks/02_leakage_audit.ipynb](notebooks/02_leakage_audit.ipynb).
- **Phase 3 (Frozen Splits):** Patient-grouped (Figshare), duplicate-grouped (Kaggle), clean official Kaggle test, and image-level control splits (`src/data/splitting.py`) with SHA-256 hashes in [splits_hashes.json](data/manifests/splits_hashes.json) and `pytest` overlap verification (`tests/test_splits.py`).
- **Phase 4–5 (Preprocessing & Custom CNN):** `224x224` caching, training-only normalization stats, training-only augmentation (`src/data/preprocessing.py`, `src/data/dataset.py`), 4-stage `CustomCNN` (`src/models/cnn.py`, `1,173,411` params for 3 classes / `1,173,668` for 4 classes; `5.78–6.13 ms` MPS / `36.02–37.51 ms` CPU batch-1 latency), YAML-driven trainer (`src/training/train_cnn.py`), and E02/E05 runner (`experiments/leakage/run_e05_cnn.py`).

## Quickstart & Reproduction

```bash
# 1. Activate environment (Python 3.11.15, PyTorch 2.2.2)
source .venv/bin/activate

# 2. Run all unit & leakage tests (18 tests)
pytest -v

# 3. Reproduce Phases 1-4 (audit, caching; splits already frozen in data/manifests/)
python -m src.data.convert_figshare --config configs/audit.yaml
python -m src.data.inventory --config configs/audit.yaml
python -m src.data.deduplication --config configs/audit.yaml
python -m src.data.preprocessing --config configs/cnn.yaml

# Note: splits_*.csv are frozen. Do NOT regenerate unless intentional (--force-regenerate).
```

## Running Custom CNN Training (E02 & E05)
Full 3-seed (`42, 123, 2026`) training runs are ready to execute on GPU/Colab or MPS:

```bash
# Phase 4 acceptance check: overfit 64 Figshare training images (verified: 100% acc / 1.0000 macro-F1)
python -m src.training.train_cnn --config configs/cnn.yaml --dataset figshare \
  --split-file data/manifests/splits_figshare_patient_reviewed_demo.csv --fold 0 --seed 42 --overfit-test 64

# Single run example (Figshare patient-level fold 0, seed 42)
python -m src.training.train_cnn --config configs/cnn.yaml --dataset figshare \
  --split-file data/manifests/splits_figshare_patient_reviewed.csv --fold 0 --seed 42

# Full E02 + Custom CNN E05 suite (39 runs, 3 seeds)
# Includes the cleaned official Kaggle holdout as a separate evaluation.
python -m experiments.leakage.run_e05_cnn --config configs/cnn.yaml --run --resume
```

Use `--dataset figshare` or `--dataset kaggle` to train one track at a time. The runner verifies the frozen split checksums before training. Resume skips runs with matching configurations and split hashes that have both metrics and predictions. The Custom CNN E05 table includes accuracy, macro-F1, and per-class F1 differences once both regimes for a dataset have all planned runs.

## Key Documentation
- [DECISIONS.md](DECISIONS.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [experiments/leakage/leakage_report.md](experiments/leakage/leakage_report.md)
- [docs/ai_log.md](docs/ai_log.md)
