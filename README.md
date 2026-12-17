# BrainScan AI — Kaggle Brain Tumor MRI Classification & MedCAM XAI

> **Research prototype — not for clinical use.** This project is for learning and research only and must never be used for clinical decisions.

[Research results and evaluation instructions](docs/study/README.md) cover three seeds, external MRI cohorts, robustness, preprocessing and calibration. See also the [project and literature comparison](docs/Final_Project_Comparison.md).

BrainScan AI is a local web app and research benchmark for classifying one brain MRI slice as glioma, meningioma, pituitary tumour or no tumour. The landing page explains the dataset audit, and MRI Analysis runs one classifier or compares all seven. Both pages use the same dark background.

## Presentation guide

1. **Problem and prior work.** Introduce four-class brain MRI slice classification. Use the [literature and project comparison](docs/Final_Project_Comparison.md) for background. Include the dataset and split alongside each published accuracy so the audience can interpret the comparison.
2. **Dataset and split.** The original Kaggle dataset contains **7,200 MRI slices**. After auditing duplicates and reviewing cross-class conflicts, we retained one representative per detected group. The frozen benchmark uses **2,850 slices**, with 2,035 for training, 407 for validation and 408 for testing. Patient identifiers are unavailable, so patient-level independence remains unverified. [Dataset documentation](docs/dataset_documentation.md) · [Duplicate audit](experiments/leakage/leakage_report.md)
3. **Models and results.** Show the Custom CNN baseline, the six comparison models, and the table below. Add one confusion matrix and its per-class precision and recall from **Model Lab → Detailed evaluation reports**. [Benchmark CSV](results/tables/kaggle_models_summary.csv) · [Per-run metrics](results/metrics)
4. **Our contributions and demo.** Show the orientation-aware duplicate audit, matched seven-model evaluation, calibrated predictions with an **Unsure** outcome, and the clickable error explorer. Use **Use example scan** in MRI Analysis for a reproducible live demo. Add a saved MedCAM figure and explain that it shows which regions influenced a prediction. [Saved MedCAM figures](results/figures/medcam) · [Prediction audit](reports/prediction_audit/README.md)

## Local web workspace

**MRI Analysis uses all three training seeds.** The launcher downloads missing files for all 21 checkpoints and checks their SHA-256 hashes before use. The original training workspace can also read the extra files directly from the benchmark and MedViT output directories under `kaggle_runs/study_123_2026/`. Files use the name `kaggle_MODEL_unique_clean_sSEED_f0_best.pt` and the [recorded SHA-256 hashes](docs/study/checkpoints.csv). No retraining is needed.

Install Python 3.11 and Node.js 22.12+ with npm. With Git installed, run

```bash
git clone https://github.com/Janci-Kundana/brainscan.git
cd brainscan
python run.py
```

If your system uses a different Python command, use `python3.11 run.py` on macOS/Linux or `py -3.11 run.py` on Windows. The first run needs internet access to install dependencies in `.venv-web` and `frontend/node_modules`, build the interface and download up to 1.4 GiB of weights from [v1.0.0 for seed 42](https://github.com/Janci-Kundana/brainscan/releases/tag/v1.0.0) and [v1.1.0 for seeds 123 and 2026](https://github.com/Janci-Kundana/brainscan/releases/tag/v1.1.0). You can upload your own images without the training dataset or retraining.

The launcher opens [MRI Analysis](http://127.0.0.1:8000/analysis/) in your browser. Keep the terminal open and press Ctrl+C to stop. Run the same command to restart. Use `--port 8765` if port 8000 is busy or `--no-browser` to skip opening the browser.

### Manual setup for development

From the project root, in a Python virtual environment, run

```bash
python -m pip install -r backend/requirements.txt
npm --prefix frontend --workspaces=false ci
npm --prefix frontend --workspaces=false run build
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

For frontend development, keep the API on port 8000, run `npm --prefix frontend --workspaces=false run dev` in a second terminal and open the URL printed by Vite. Vite forwards `/api` requests and saved `/medcam` images to the local backend.

### Node workspace with the multi-dataset trainer

Run these commands from the project root to build the shared frontend and start the Node server.

```bash
npm install --workspaces=false --no-package-lock
npm --prefix frontend --workspaces=false ci
npm run build
npm start
```

Open [MRI Analysis](http://localhost:3000/analysis/) and select **Model Lab** to find the multi-dataset trainer. This workflow uses local screening for uploaded scans. The Python workspace runs the checkpoint-backed benchmark. To use Vite with the Node server, set `BRAINSCAN_API_URL` to `http://127.0.0.1:3000` before starting Vite.

### Use the workspace

- In [MRI Analysis](http://127.0.0.1:8000/analysis/), choose or drop a de-identified 8-bit PNG or JPEG slice, or select **Use example scan** to load the bundled Kaggle image. Uploads can be up to 10 MiB and 12 megapixels, with a minimum of 32 pixels per side. The local API processes uploads in memory on CPU and downloads missing weights on first use when started manually.
- **Run model** uses the selected classifier (MobileNetV2 by default). Each run averages the four-class probabilities from seeds 42, 123 and 2026 equally, then applies temperature scaling fitted on 396 screened validation slices. Grad-CAM uses gradients of the pooled winning score across all three networks. Select **Show Grad-CAM** in the scan preview when a heatmap is available.
- **Compare all 7 models** averages the seven calibrated distributions, then applies ensemble temperature scaling. Agreement counts each model’s top choice before its individual cutoff. Select a result row to inspect that model’s scores and heatmap. Reported times measure the forward pass only.
- In **Model Lab**, cards show [three-seed predictions](docs/study/all_seed_predictions.json) on the 408 test slices before screening. Open **Detailed evaluation reports** to explore the published seed-42 confusion matrices, per-class results and available MedCAM examples. Select a count in the matrix to inspect example cases. The [landing page dataset section](http://127.0.0.1:8000/#datasets) describes the split.

The server screens format, dimensions, opacity, colour and image appearance before classification. The profile cannot establish that a file is an MRI. If the input fails screening, the server returns HTTP 422. If confidence is too low, or fewer than five models agree for the ensemble, the affected result withholds its label, class distribution and overlay. Accepted member models remain inspectable when the ensemble abstains. Scores can be wrong even with unanimous agreement. Heatmaps show model influence and cannot delineate a tumour.

### API-only preprocessing experiment

MRI Analysis uses the default preprocessing and requests `all_seeds=true` on both prediction endpoints. The response lists the seeds used. Direct API calls without this parameter retain the original seed-42 behavior for reproducibility. Experimental Z-score is available only for seed 42.

With the full research dependencies and study outputs, use `python -m experiments.fit_all_seeds NEW_FOLDER` to reproduce the separate validation profile. Use `python -m experiments.evaluate_all_seeds NEW_REPORT.json` to recompute the website benchmark from the saved test probabilities. These metrics describe averaged predictions, which can differ from the mean of three accuracy scores.

To test experimental foreground Z-score matching, send a raw scan to `POST /api/predict?model=mobilenetv2&zscore=true` or `POST /api/compare?zscore=true` with `Content-Type` set to `image/png` or `image/jpeg`. Both endpoints return the applied `zscore` boolean. The API screens the original image before matching foreground brightness and contrast. The experiment uses a separate calibration profile, and Grad-CAM uses the original image as its background. Fit a profile with `python -m experiments.fit_zscore new_profile.json` from the project root with the research dependencies and local validation cache.

### Reproduce the reliability checks

The [saved policy](configs/reliability_s42.json) runs without the dataset and is tied to the release checkpoint hashes. The API uses its input screen for all uploads. Three-seed predictions use the [separate calibration profile](configs/reliability_all_seeds.json). To refit and audit with the local dataset, install SciPy, scikit-learn, scikit-image and httpx in the backend environment. Run these commands at the repository root.

```bash
python -m experiments.fit_reliability
python -m experiments.audit_workspace
```

Restart the API after refitting. See the [audit notes](reports/prediction_audit/README.md) for operating points, counts and limitations. The 408 test images were excluded from fitting. Shared patient or image groups can still bias performance on this split. The [follow-up study](docs/study/README.md) reports exploratory results on two external cohorts. Patient-level validation on an independent cohort remains outstanding.

For the API tests, install `pytest` and `httpx` and run `python -m pytest tests/test_workspace.py tests/test_checkpoints.py`. The live comparison test uses the local test slice and seven checkpoints when available.

## Seed 42 benchmark

All seven models used fold 0 of the frozen unique split. The [benchmark table](results/tables/kaggle_models_summary.csv) reports test scores on 408 images. Each model has one run. The [metrics](results/metrics), [predictions](results/predictions) and [MedCAM overlays](results/figures/medcam) are available for each run.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Custom CNN | 83.82% | 84.42% |
| ResNet18 | 95.59% | 95.60% |
| MobileNetV2 | 97.06% | 97.03% |
| ConvNeXt V2-Tiny | 96.08% | 96.25% |
| MedViT V2-Tiny | 93.63% | 92.80% |
| MobileNetV4 Conv Medium | 96.08% | 95.88% |
| DINOv3 ConvNeXt-Tiny | 94.85% | 94.63% |

This table uses the seed-42 benchmark predictions before the app’s screening and confidence cutoffs. The [multi-seed study](docs/study/README.md) and [accepted-case metrics](reports/prediction_audit/README.md) report separate evaluations.

### Comparison with the separate BrainScan project

The [documented comparison](docs/Final_Project_Comparison.md) uses the original benchmark snapshots from both projects. Both started from the same 7,200 Kaggle images and evaluated on different partitions.

| Measure | This project | Separate BrainScan project |
| --- | --- | --- |
| Split approach | One representative per detected duplicate group | Retains images and keeps grouped files together |
| Training / validation / test images | 2,035 / 407 / 408 | 5,143 / 1,028 / 1,029 |
| Classifiers in the local app | Seven | Three |
| Best reported accuracy on each split | 97.06% (MobileNetV2) | 98.06% (ResNet18) |

Only 56 images appeared in both test sets, and the training sets also differed. The reported scores describe each benchmark, and a direct accuracy ranking would require a shared split.

### Benchmark implementation

ConvNeXt V2-Tiny and DINOv3 ConvNeXt-Tiny ran on Apple MPS. MedViT V2-Tiny used the [Kaggle GPU training script](experiments/kaggle_models/medvit_kaggle.py) and reached its best validation macro F1 at epoch 40.

### Run the trained models

In a Python 3.11 virtual environment at the repository root, run:

```bash
python -m pip install -r requirements-inference.txt
python verify_models.py
```

The first run downloads missing seed-42 checkpoints from [GitHub Releases](https://github.com/Janci-Kundana/brainscan/releases/tag/v1.0.0) into `checkpoints/` (about 472 MiB for all seven). The script checks SHA-256 before loading each model. Later runs work offline. If a local file differs from the release, move it to a backup location before retrying. The script preserves existing files.

Run `python verify_models.py --all-seeds` to check all 21 checkpoints. To download and check only one seed-42 model, run `python verify_models.py --model mobilenetv2`. Add `--image path/to/scan.jpg` for a local research image. Without an image, the script uses a sample from the local dataset when available, otherwise a synthetic tensor. A PASS means inference worked. It does not measure accuracy.

For a full benchmark, supply the [Kaggle dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) under `Kaggle_Dataset/`. The DINOv3 model uses Meta's DINOv3 weights and is subject to the [DINOv3 license](licenses/DINOv3-LICENSE.md).

## Scope & Pipeline (Kaggle Dataset, Orientation-Aware Deduplication)
- **Phase 0–1 (Kaggle Inventory & EDA):** Unified inventory and quality audit (`7,200` Kaggle Brain Tumor MRI v2 images across `glioma`, `meningioma`, `notumor`, `pituitary`, `0` corrupt) with upright + H-Flip/V-Flip/Rot180 perceptual hashes in `src/data/inventory.py`, [dataset_card.json](data/manifests/dataset_card.json), and [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- **Phase 2 (Experiment E01 — Orientation-Invariant Leakage Audit):** Audited exact SHA-256, decoded `256x256` grayscale SHA-256, and `pHash` across upright, H-Flip, V-Flip, and Rot180 (`T=4`), revealing **`1,242 / 1,600 (77.62%)`** official Kaggle `Testing` leakage (**`100.00%`** in `notumor`) across `2,858` unique clusters (`src/data/deduplication.py`, [leakage_report.md](experiments/leakage/leakage_report.md), [notebooks/02_leakage_audit.ipynb](notebooks/02_leakage_audit.ipynb)).
- **Phase 3 (Cross-class cleanup and frozen split)** removed 32 verified cross-class duplicates across eight clusters using orientation-aware Pearson correlation. The [frozen split](data/manifests/splits_kaggle_unique_clean.csv) contains 2,850 representative slices, with 2,035 for training, 407 for validation and 408 for testing. The project’s duplicate checks found zero crossings for the orientations they test. Patient-level independence remains unverified.
- **Phase 4–6 (Unified 7-Model Benchmark & MedCAM):** `224x224` caching, training-only normalization & inverse-frequency class weights (`src/data/preprocessing.py`, `src/data/dataset.py`, `src/training/train_kaggle_models.py`), multi-model benchmark (`experiments/kaggle_models/run_kaggle_benchmark.py`), and MedCAM XAI overlays (`src/explainability/medcam_xai.py`) across:
  - Baselines: `cnn` (`CustomCNN`), `resnet18`, `mobilenetv2`
  - Modern & Foundation Models: `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`

## Quickstart & Reproduction

```bash
# 1. Activate environment (Python 3.11.15, PyTorch 2.2.2)
source .venv/bin/activate

# 2. Run all unit, anti-leakage, model, and MedCAM tests
pytest -v

# 3. Train any Kaggle model with MedCAM overlays on the unique image split
python -m src.training.train_kaggle_models --config configs/mobilenetv2.yaml --seed 42 --run-medcam

# 4. Aggregate all trained Kaggle architectures
python -m experiments.kaggle_models.run_kaggle_benchmark --aggregate-only
```

- **Google Colab GPU notebook:** [notebooks/03_kaggle_models_colab.ipynb](notebooks/03_kaggle_models_colab.ipynb) trains all 7 Kaggle models (`cnn`, `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`) on `splits_kaggle_unique_clean.csv` with MedCAM overlays on a Colab GPU. *(Note: pretrained `dinov3_convnext_tiny` requires accepting the Hugging Face license and setting `HF_TOKEN`.)*

## Key Documentation
- [DECISIONS.md](DECISIONS.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [experiments/leakage/leakage_report.md](experiments/leakage/leakage_report.md)
- [docs/ai_log.md](docs/ai_log.md)

## Model Lab evaluation

Model Lab loads `/api/results/evaluation` for the benchmark and falls back to `/evaluation/evaluation.json` if the API report is unavailable. To generate a local report, use completed metrics JSON files and their matching best checkpoints. Use one run per architecture from the same seed on the frozen unique Kaggle split. The default output directory is `frontend/public/evaluation/`. Rebuild the frontend after changing its contents when serving the production build.

```powershell
python -m experiments.kaggle_models.publish_evaluation results/metrics/kaggle_resnet18_unique_clean_s42_f0.json results/metrics/kaggle_mobilenetv2_unique_clean_s42_f0.json --checkpoints checkpoints --generate-overlays
```

Use the actual receipt filenames if the training export uses a different run tag. Use `--cache-dir` if the Kaggle image cache was moved and `--device cuda` if desired. The exporter selects confidence thresholds at 90% target coverage and selects the strongest validation macro-F1 single model and equal-weight pair before reading test images. The weakest class comes from validation recall. Test results report the baseline and ensemble macro-F1 and recall for that class. Existing MedCAM figures are used when available. `--generate-overlays` adds a representative example for populated confusion cells.

### External challenge set

Provide `--external-manifest path/to/cases.csv` with columns `id,kind,path,source,label,label_evidence`. Paths are relative to the CSV. Supply a source and label evidence for each `real_mri` case. Use `synthetic` or `unsuitable` with a blank label for stress tests. Count only eligible real MRI cases toward external accuracy. The audit checks the full Kaggle inventory using file and decoded hashes and orientation-aware perceptual hashes. It can exclude detected repeats and cannot certify patient independence. Preserve public provenance and keep patient information out of the CSV.

The same validation threshold is used for Kaggle and external results. The exporter reports answered cases and accuracy among answered real cases. Synthetic and unsuitable cases show model behavior individually. Include only scans and metadata approved for use in the local or hosted evaluation viewer. Generated reports live under `frontend/public/evaluation/` and are ignored by Git. The manifest and external scan files stay outside the public output.

### Margin-crop ablation

Run this after reviewing the error explorer and deciding that a border-crop experiment is warranted. This trains both variants using a fixed split, seed, architecture, and settings. Both training runs stop before test evaluation. The crop is selected only if it improves validation macro-F1. The selected checkpoint is evaluated once on test and the script writes the report to the work directory and the configured publish directory.

Training and standalone MedCAM exports align heatmaps with the cropped MRI the model saw. The standalone exporter uses the checkpoint’s model and preprocessing metadata when available and requires all model weights to load before writing any figures.

```powershell
python -m experiments.kaggle_models.run_margin_ablation --config configs/resnet18.yaml --work-dir data/raw/margin-ablation --seed 42 --margin 0.05
```
