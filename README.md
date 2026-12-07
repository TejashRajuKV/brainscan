# BrainScan AI

Research prototype. Do not use for clinical decisions.

BrainScan AI studies how duplicate images and patient overlap affect brain tumour classification from 2D MRI slices. It will compare a custom CNN, ResNet18 and MobileNetV2 on frozen splits. Figshare uses patient groups and provides tumour masks for explainability evaluation. Kaggle uses duplicate groups because patient IDs are unavailable.

## Repository layout

```text
configs/           Shared, model-specific and audit YAML settings
data/manifests/    Dataset inventories, audit outputs and frozen split manifests
data/raw/          Local dataset downloads (ignored by Git)
data/processed/    Local image and mask cache (ignored by Git)
src/
  data/            Inventory, auditing, splitting and preprocessing
  models/          PyTorch model definitions
  training/        Seeding and training
  evaluation/      Metrics, calibration and robustness
  explainability/  Grad-CAM, occlusion and tumour-mask comparison
  reliability/     Shortcut and uncertainty analysis
  utils/           Shared utilities
experiments/       Leakage, shortcut-learning and robustness experiments
notebooks/         Data exploration and results analysis
backend/           FastAPI inference service
frontend/          Research demo interface
results/           Metrics, predictions, figures and tables
checkpoints/       Local model weights (ignored by Git)
tests/             Automated checks
docs/              Project working notes and AI assistance log
reports/           Research reports and presentation materials
```

## Phase 0 setup on Windows

Use Python 3.10 or newer. The pinned dependencies cover configuration and the seed checks. A CPU build of PyTorch is sufficient for these checks.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.version); print('PyTorch', torch.__version__); print('CUDA available', torch.cuda.is_available())"
```

The project document defines the build phases and acceptance tests. Phase 1 begins with dataset download and inventory. The audit and split freeze precede final training, and checkpoint selection uses validation macro-F1.

## Frontend preview

From the repository root, install the React and Vite dependencies and start the development server.

```powershell
cd frontend
npm ci
npm run dev
```

The landing page at `/` introduces the research question, methodology and datasets. Open `/analysis/` to preview a PNG or JPEG locally, view the illustration, or switch to Model Lab and Dataset Lab. The preview has no inference API connection and displays no experimental results. Use `npm run build` to generate both pages for static hosting.
