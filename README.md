# BrainScan AI — Kaggle-only classification

> Research prototype — not for clinical use.

## Current scope (14 December 2026)

The primary objective is four-class brain MRI classification using the Kaggle dataset: glioma, meningioma, pituitary tumour and no tumour. Duplicate/leakage controls are dataset quality safeguards, not the main research objective.

| Owner | Active work |
| --- | --- |
| Janci | Kaggle model training, common split, metrics, checkpoints and MedCAM |
| Anil | External MRI inference, preprocessing, screening and generalisation using shared checkpoints |
| Tejash | Application integration, literature review, ablation study coordination and presentation |

Compare Custom CNN, ResNet18, MobileNetV2, MobileNetV4, ConvNeXt V2, MedViT V2 and DINOv3. Reuse existing checkpoints only when architecture, split and preprocessing match. Do not restart another teammate's training or regenerate frozen splits without agreement.

External real MRI images are evaluation inputs, not additional training data under the current scope. Synthetic images are optional stress tests, not clinical accuracy evidence. Unsupported or uncertain inputs must not be presented as reliable diagnoses.

## Shared handoff

Record dataset version, split hash, class order, preprocessing, checkpoint hash, model configuration and evaluation metrics for each run. Compare on the same held-out split. Report accuracy, macro-F1, class-wise precision/recall/F1, confusion matrix, and explainability limitations. Conduct controlled ablations and cite verified literature with comparable protocols.

## Historical material

Figshare, segmentation, cross-dataset and leakage-centric experiments below are **legacy research**, not active deliverables. Retained for reproducibility and to avoid breaking existing scripts or teammates' branches. Do not run the old full-study commands for the revised project.

<details>
<summary>Archived original README and reproduction instructions</summary>


> **Research prototype — not for clinical use.** This project is for learning and research only and must never be used for clinical decisions.

BrainScan AI studies how duplicate images and related MRI slices affect reported brain tumour classification performance. It compares a Custom CNN, ResNet18 and MobileNetV2 on frozen splits and exposes the results in a local research demo.

The Figshare track classifies glioma, meningioma and pituitary tumour. The Kaggle track adds a no-tumour class. Its held-out check reports missed tumours, false alarms and abstentions on individual slices. Kaggle lacks patient IDs, so this check cannot establish performance on independently verified unseen patients. [Tumour-presence results](results/tables/e06_kaggle_image_check_cnn_s42_f0.json)

## Project status

The grouped comparison is published for all three models. E05 is complete for the Custom CNN (39 runs) and the guide's Figshare reference model, ResNet18 (30 runs). Image-level macro-F1 was higher by 0.63 percentage points for the Figshare CNN, 3.40 for the Kaggle CNN, and 4.68 for Figshare ResNet18. The split regimes held out different images. [Research report](reports/brainscan_research_report.md) · [CNN results](results/tables/e05_leakage_inflation_cnn.csv) · [ResNet18 results](results/tables/e05_resnet18_figshare_summary.csv) See the [updated project plan](docs/project_plan.md) for the guide's acceptance checklist, delivered features and work still needed.

### Data and training pipeline

- **Phase 0–1 (Data & EDA):** Figshare `.mat` conversion to 16-bit PNGs + binary masks (`src/data/convert_figshare.py`), unified inventory and quality checks (`src/data/inventory.py`), verified [dataset_card.json](data/manifests/dataset_card.json), EDA figures, and [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- **Phase 2 (Experiment E01 — Duplicate & Leakage Audit):** Exact SHA-256, decoded `256x256` grayscale SHA-256, vectorized 64-bit pHash sweep (`T ∈ {2, 4, 6, 8, 10}`), union-find clustering, official Kaggle cross-split leakage, Kaggle-vs-Figshare overlap, label conflict detection (`src/data/deduplication.py`), [leakage_report.md](experiments/leakage/leakage_report.md), and [notebooks/02_leakage_audit.ipynb](notebooks/02_leakage_audit.ipynb).
- **Phase 3 (Frozen Splits):** Patient-grouped (Figshare), duplicate-grouped (Kaggle), clean official Kaggle test, and image-level control splits (`src/data/splitting.py`) with SHA-256 hashes in [splits_hashes.json](data/manifests/splits_hashes.json) and `pytest` overlap verification (`tests/test_splits.py`).
- **Phase 4–5 (Preprocessing & Custom CNN):** `224x224` caching, training-only normalization stats, training-only augmentation (`src/data/preprocessing.py`, `src/data/dataset.py`), 4-stage `CustomCNN` (`src/models/cnn.py`, `1,173,411` params for 3 classes / `1,173,668` for 4 classes; `5.78–6.13 ms` MPS / `36.02–37.51 ms` CPU batch-1 latency), YAML-driven trainer (`src/training/train_cnn.py`), and E02/E05 runner (`experiments/leakage/run_e05_cnn.py`).

## Quickstart & Reproduction

```bash
# 1. Activate environment (Python 3.11.15, PyTorch 2.2.2)
source .venv/bin/activate

# 2. Run the unit, API and leakage tests
pytest -v

# 3. Reproduce Phases 1-4 (audit, caching; splits already frozen in data/manifests/)
python -m src.data.convert_figshare --config configs/audit.yaml
python -m src.data.inventory --config configs/audit.yaml
python -m src.data.deduplication --config configs/audit.yaml
python -m src.data.preprocessing --config configs/cnn.yaml

# Note: splits_*.csv are frozen. Do NOT regenerate unless intentional (--force-regenerate).
```

To reproduce a published table from a clean checkout with the Python dependencies installed, run `python -m experiments.shortcut_learning.run_e06_metadata`. This check uses the committed manifests and image statistics and regenerates [the E06 metadata table](results/tables/e06_metadata_baseline.csv).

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

### Verified grouped benchmark archive

Anil's original grouped benchmark archive is complete for all **54 runs**. It contains 18 runs per model across Custom CNN, ResNet18 and MobileNetV2. Each model has 15 Figshare runs and three Kaggle runs. The restored archive combines the original checkpoint and explainability ZIP with the previously shared Custom CNN metrics and predictions. Each run has an epoch history, held-out predictions and the matching best checkpoint. The archive also contains explainability records for all 54 runs and 63 case figures. [Verified run inventory](results/tables/grouped_benchmark_archive.csv) · [Published scores](results/tables/transfer_per_run.csv)

With `BrainScan_Grouped_Benchmarks_and_Explainability.zip` in the project root, restore the local archive and regenerate the grouped benchmark tables and figures without retraining:

```bash
python -m experiments.import_grouped_benchmark
python -m src.evaluation.compare --results data/raw/anil-grouped-benchmark/results
```

The importer verifies checkpoint and prediction hashes, held-out membership and labels, explainability provenance, and agreement with the published accuracy and macro-F1. It saves the original files under `data/raw/anil-grouped-benchmark/` and writes the verification inventory to `results/tables/`. The ZIP and restored weights are local files. Use `--archive` if the ZIP is stored elsewhere.

Regeneration matched the published run coverage, per-run and per-class scores, paired E03 intervals, and E04 cost table across the full archive.

### Training and analysis commands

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
python -m experiments.robustness.plot_summary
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

Open the [landing page](http://127.0.0.1:8000/) for the robot guide and anatomy illustrations, the [3D brain explorer](http://127.0.0.1:8000/brain/) for the interactive anatomy view, or [MRI Analysis](http://127.0.0.1:8000/analysis/) for the research workspace.

- **MRI Analysis** offers single-image inference and Grad-CAM or occlusion, with optional calibrated confidence and image screening. Comparison mode shows all available checkpoints for the selected dataset and offers an equal-weight average when all three are available and none abstains.
- **Batch and exports** support up to 20 PNG or JPEG images per batch, each up to 10 MB. The browser generates prediction CSVs and downloadable HTML research reports. HTML reports can include scan pixels in overlays.
- **Privacy** The browser strips PNG ancillary metadata, re-encodes JPEG images and sends a generic filename. The local demo uses uploads for the request and does not retain them. Remove identifying text embedded in the image pixels before uploading.
- **Model Lab and Dataset Lab** show the saved benchmark tables, training curves, dataset summaries and leakage figures.

Place a verified training checkpoint in `checkpoints/demo/` as `{dataset}_{model}.pt` where the dataset is `figshare` or `kaggle` and the model is `cnn`, `resnet18`, or `mobilenetv2`. A matching `{dataset}_{model}.calibration.json` is optional and must contain the exact checkpoint checksum. Set `BRAINSCAN_CHECKPOINTS` to use a different directory. Checkpoints are local artifacts and are not downloaded or tracked by Git. For frontend development, run `npm --prefix frontend run dev` with Uvicorn running. The development proxy defaults to port 8000.

Choose **Tumour or no tumour?** for Kaggle classifiers, **Classify tumour type** for Figshare classifiers, or **View segmentation mask** for the E10 pilot. Kaggle's binary display collapses the top predicted class into tumour present or no tumour, after applying the checkpoint's confidence rule. The runnable sample gallery uses the same analysis endpoints as uploads.

To enable live U-Net segmentation, copy the E10 pilot weights from `data/raw/future-work/e10_f0_s42.pt` to `checkpoints/demo/figshare_unet.pt` and restart the API. The U-Net mask is a separate research output from the classifier and uses the E10 pilot's 96 × 96 input. The gallery's Figshare samples 2491 and 496 include the recorded outlines from [Jun Cheng's dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427). The cardiac MRI is frame 1 of [G. D. Clarke's public-domain cine example](https://commons.wikimedia.org/wiki/File:Short_axis_tags.gif).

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
python -m experiments.shortcut_learning.run_e06_image_check checkpoints/demo/kaggle_cnn.pt --cache-dir data/processed/cache_224 --image-screen checkpoints/demo/kaggle.image-screen.json
```

Install the image-screen parameters as `checkpoints/demo/{dataset}.image-screen.json` to activate the optional gate. The risk–coverage measurement depends on the checkpoint and screen in use. The batch reads one image at a time from the browser and writes no scan files to result directories.

The E06 image check uses a fixed checkpoint and the frozen Kaggle duplicate-grouped test split. It compares full images with border-only and centre-only inputs, then reports tumour-presence metrics before and after the installed screen and confidence rule. It does not fit model weights or thresholds.

## Optional and future experiments

The five full-fold pilots are complete. See the [pilot receipts](results/tables/future_work_figshare.json) and the [18-run EfficientNet-B0 benchmark](results/tables/efficientnet_b0_summary.csv). Run each research pilot on the frozen, reviewed Figshare patient split. The E10 mask root is the directory containing the manifest's relative mask paths. It defaults to the repository root.

```bash
python -m experiments.run_future_work e10 --cache-dir data/processed/cache_224
python -m experiments.run_future_work e11 --cache-dir data/processed/cache_224
python -m experiments.run_future_work e12-vae --cache-dir data/processed/cache_224
python -m experiments.run_future_work e12-diffusion --cache-dir data/processed/cache_224
python -m experiments.run_future_work vit --cache-dir data/processed/cache_224
```

Each command writes its metrics receipt and checkpoint under `data/raw/future-work`. The default is a single-fold CPU pilot. Use `--epochs 1 --limit 24 --generated 6` for a smoke run. Smoke outputs have a separate filename suffix. E11 uses bundled non-MRI control images. E12 trains the generators on real training slices and tests the classifiers on real held-out slices.

For the E05 pretrained Figshare follow-up, run both ResNet18 split types with the same config, seeds and folds, then aggregate the verified receipts. EfficientNet-B0 is an optional grouped benchmark. Pass `--config` to override machine-specific paths for an explicitly selected model.

```bash
python -m experiments.run_transfer --run --dataset figshare --model resnet18 --results data/raw/e05-resnet18 --checkpoints checkpoints/e05-resnet18
python -m experiments.run_transfer --run --dataset figshare --model resnet18 --figshare-imagelevel --results data/raw/e05-resnet18 --checkpoints checkpoints/e05-resnet18
python -m experiments.leakage.summarize_pretrained --config configs/resnet18.yaml --results data/raw/e05-resnet18 --checkpoints checkpoints/e05-resnet18
python -m experiments.run_transfer --run --model efficientnet_b0 --results data/raw/efficientnet --checkpoints checkpoints/efficientnet
```

On the machine with the completed run bundles, this command checks the frozen manifests and saved run artifacts and republishes the E05 run receipts, ResNet18 summary, EfficientNet-B0 results and future-pilot metrics:

```powershell
python -m experiments.publish_completed_studies --cnn data/raw/e05-local --reuse-grouped-from 'BrainScan_Anil_18_Grouped_Custom_CNN_Runs (1)/results' --future data/raw/future-work --figure results/figures/e05_split_comparison.png
```

The Model Lab reliability section includes class-wise intervals and failure examples for the three local Figshare demo checkpoints. Rebuild the [class interval table](results/tables/demo_figshare_class_intervals.csv) from the published held-out predictions:

```bash
python -m experiments.run_demo_class_intervals results/explainability/figshare_cnn_demo results/explainability/figshare_resnet18_demo results/explainability/figshare_mobilenetv2_demo
```

### Patient aggregation, reverse transfer and ONNX export

```bash
python -m experiments.run_prediction_summary --cohort benchmark --source results
python -m experiments.run_cross_dataset checkpoints/demo/kaggle_cnn.pt --cache-dir data/processed/cache_224
python -m experiments.run_cross_dataset checkpoints/demo/kaggle_cnn.pt --cache-dir data/processed/cache_224 --slice-filter
python -m pip install onnx==1.17.0 onnxruntime==1.20.1
python -m experiments.export_onnx checkpoints/demo/figshare_cnn.pt --cache-dir data/processed/cache_224
```

Use `--cohort pilot` for preliminary training receipts. The ensemble requires all three model predictions from the same fold and seed. The forward evaluation preserves the existing audit against the full Figshare inventory and excludes linked Kaggle duplicate groups. The default reverse evaluation excludes reviewed Figshare patient groups linked to the Kaggle checkpoint's train or validation partitions. The slice-filtered sensitivity analysis can still contain other slices from linked patients. The ONNX benchmark compares warmed single-slice inference after preprocessing and records logits parity and CPU thread counts.

</details>
