# BrainScan AI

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
- [Model card](MODEL_CARD.md)
- [Research report and project acceptance checklist](reports/brainscan_research_report.md)
- [App and evaluation review follow-up](reports/review_followup.md)
- [Grouped results notebook](notebooks/03_results.ipynb) and [failure analysis notebook](notebooks/04_error_analysis.ipynb)
- [DECISIONS.md](DECISIONS.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [experiments/leakage/leakage_report.md](experiments/leakage/leakage_report.md)
- [docs/ai_log.md](docs/ai_log.md)

## Transfer learning, explainability, and robustness (E03, E04, E07, E08)

Use the same verified dataset files and reviewed Figshare and grouped Kaggle splits for all three models. The default transfer plan covers five Figshare folds, one Kaggle fold, and seeds 42, 123, and 2026. The runner checks the frozen split hashes before training and resumes from completed runs. ImageNet weights download on the first transfer run.

```bash
# Run the full study and resume completed training and analysis steps on restart.
python -m experiments.run_anil_study

# Print the full model, dataset, fold, and seed plan.
python -m experiments.run_transfer --model cnn --model resnet18 --model mobilenetv2

# Train both transfer models. Matching CNN baseline results can be reused if available.
python -m experiments.run_transfer --run
python -m experiments.run_transfer --model cnn --run

# Generate coverage, per-run and per-class scores, paired E03 intervals, E04 cost,
# confusion matrices, and case indexes from saved metrics and predictions.
python -m src.evaluation.compare

# Example E07 and E08 commands for the prespecified Figshare fold 0, seed 42 checkpoint.
python -m experiments.run_explainability checkpoints/figshare_resnet18_patient_reviewed_s42_f0_best.pt
python -m experiments.robustness.run_e08 checkpoints/figshare_resnet18_patient_reviewed_s42_f0_best.pt
```

The study runner saves a `*_latest.pt` recovery checkpoint after each completed training epoch. It restores model, optimizer, scheduler, and random state if that run is interrupted. The separate `*_best.pt` model is selected using validation macro-F1 and used for held-out analysis. A direct call to `src.training.train_cnn` can enable epoch recovery with `--resume-training`.

Add `--dataset`, `--model`, `--fold`, or `--seed` to run a subset of the plan. E03 pairs image IDs on the same split, fold, and seed and uses the same bootstrap draw of patient or duplicate groups for both models. Check `results/tables/transfer_coverage.csv` before using a summary as a full study result. E04 separates latency by inference device.

E07 writes predicted-class Grad-CAM mask overlap against random and centre baselines on Figshare. It also saves Grad-CAM and occlusion examples for correct predictions, confident errors, and low-confidence cases. E08 applies noise, brightness, contrast, blur, JPEG compression, and rotation independently before model normalization and reports the macro-F1 change from clean images. Each analysis records its checkpoint and split hashes. Keep reduced-epoch checks in a separate results directory so they cannot be counted in the study.

## Shortcut baseline and calibration

```bash
python -m experiments.shortcut_learning.run_e06_metadata
python -m experiments.run_calibration checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224
```

E06 uses the existing Kaggle group split to fit a logistic model to image size, file size, intensity, and border statistics. E09 fits temperature and the rejection threshold on validation data. It saves the paired test metrics and risk–coverage curve to `results/` and places the validation-derived calibration sidecar next to the checkpoint.

## Local research demo

```bash
python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000/analysis/). Model Lab and Dataset Lab use the checked-in result tables and figures. MRI Analysis lists the trusted checkpoints available at startup. Its responses indicate whether validation-derived calibration is installed. Uploads are used to compute the request and are not retained by the demo. The application is a local research prototype and supports a single PNG or JPEG up to 10 MB.

Place a verified training checkpoint in `checkpoints/demo/` as `{dataset}_{model}.pt` where the dataset is `figshare` or `kaggle` and the model is `cnn`, `resnet18`, or `mobilenetv2`. A matching `{dataset}_{model}.calibration.json` is optional and must contain the exact checkpoint checksum. Set `BRAINSCAN_CHECKPOINTS` to use a different directory. Checkpoints are local artifacts and are not downloaded or tracked by Git. For frontend development, run `npm --prefix frontend run dev` with Uvicorn running. The development proxy defaults to port 8000.

Run the tests with `python -m pytest -q` after installing the research and backend dependencies. A stopped E05 run can resume at its saved epoch with `--resume`. Use the same YAML and the same output and checkpoint directories when resuming.

### Review experiment commands

Use the prepared image cache and the dataset root containing the original Figshare PNGs for the following commands. Refresh the workspace after a new checkpoint is installed. Restart the local server after replacing an existing checkpoint or image screen.

```bash
python -m experiments.run_image_screen --dataset figshare --cache-dir data/processed/cache_224
python -m experiments.run_image_screen --dataset kaggle --cache-dir data/processed/cache_224
python -m experiments.run_cross_dataset checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224
python -m experiments.run_gradcam_randomization checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224
python -m experiments.run_calibration checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224 --image-screen checkpoints/demo/figshare.image-screen.json
python -m experiments.run_review_ablations --cache-dir data/processed/cache_224 --data-root . --install-demo checkpoints/demo
```

Install the image-screen parameters as `checkpoints/demo/{dataset}.image-screen.json` to activate the optional gate. The risk–coverage measurement depends on the checkpoint and screen in use. The batch reads one image at a time from the browser and writes no scan files to result directories.

### Patient aggregation, reverse transfer and ONNX export

```bash
python -m experiments.run_prediction_summary --cohort benchmark --source results
python -m experiments.run_cross_dataset checkpoints/demo/kaggle_cnn.pt --cache-dir data/processed/cache_224
python -m experiments.run_cross_dataset checkpoints/demo/kaggle_cnn.pt --cache-dir data/processed/cache_224 --slice-filter
python -m pip install onnx==1.17.0 onnxruntime==1.20.1
python -m experiments.export_onnx checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224
```

Use `--cohort pilot` for preliminary training receipts. The ensemble requires all three model predictions from the same fold and seed. The forward evaluation preserves the existing audit against the full Figshare inventory and excludes linked Kaggle duplicate groups. The default reverse evaluation excludes reviewed Figshare patient groups linked to the Kaggle checkpoint's train or validation partitions. The slice-filtered sensitivity analysis can still contain other slices from linked patients. The ONNX benchmark compares warmed single-slice inference after preprocessing and records logits parity and CPU thread counts.
