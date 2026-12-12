# AI assistance log

## 2026-12-07

Codex scaffolded the repository from the project document, created the initial YAML files and added config loading, random seeding and pytest checks. The checks compare repeated draws from the default Python, NumPy and PyTorch generators and cover invalid YAML document shapes.

Local runtime reported Python 3.11.9, NumPy 1.26.4 and PyTorch 2.11.0+cpu. PyTorch reported CUDA unavailable, and `nvidia-smi` reported a lost GPU.

Codex built a React frontend with Vite and plain CSS. The verified ThreeUI source informed the dark cinematic layout and tab navigation. The MRI illustration was generated with the built-in ImageGen tool.

> Create one original landscape 3:2 website hero image, no text, photoreal cinematic MRI research visualization. A single axial human brain MRI slice, top down, shown as a large elliptical cross-section centered at x=52% and y=49% with room around it. Detailed dark deep-teal and gray folded tissue, high fidelity MRI texture, pale icy mint accents around the contours, grain, fine thin evenly spaced concentric HUD rings around the MRI slice, sparse teal micro particles. A small focused bright orange and chartreuse pseudocolor saliency area in the right-hand side of the slice. Background uniform nearly black blue-green #050d12, edges fade seamlessly into darkness, silhouette easily readable, understated analog sci-fi medical research art. Strong contrast at center, genuinely black corners, clean technical optical aesthetic. No lettering, no logos, no labels, no spacecraft, no starscape. This is illustrative artwork for a non-clinical BrainScan AI research website.

Codex separated the landing page and research workspace into two Vite pages and generated a second illustration with the built-in ImageGen tool.

> Create an original landscape 3:2 editorial photograph-style illustration for a BrainScan AI research project website, with no typography. Overhead close-up of four adjacent brain MRI film frames on a dark glass lightbox, in a neat 2-by-2 grid. Two adjacent frames feature nearly identical axial slices, one darker and shifted slightly, to illustrate why identifying near-duplicate MRI slices matters. The other frames show different axial slice levels. Use near-black blue-green surroundings, deep teal shadows, muted silver-mint MRI details and a handful of fine faint chartreuse scan lines. Clinical imaging meets analog science-fiction instrument photography, subtle material grain, documentary and understated, slightly off-axis camera but clean readable frames. No text, no numbers, no letters, no logos, no overlays suggesting a diagnosis. Designed as a secondary section image that complements a dark hero with a luminous axial MRI visual.

Codex checked the ThreeUI source again to adapt its motion to the landing page. The React implementation uses layered parallax, canvas particles, scroll reveals, animated methodology tabs and the system reduced-motion preference.

Codex adapted the landing page's motion after inspecting Atlas Motion. The BrainScan AI page uses its own MRI imagery, a scroll-linked crossfade, and full-width research chapters. The built-in ImageGen tool generated two new illustrations.

> Single cinematic wide 3:2 image for BrainScan AI research project landing-page scroll chapter. Documentary photograph of a real-looking bright white MRI scanner in a darkened glass-and-steel imaging suite, camera positioned straight down the patient bed on the right half of the frame. The scanner bore glares softly with pale icy teal and tiny warm amber status lights, with diffuse atmospheric side lighting, dimensional gantry and polished glass reflections. Leftmost 42 percent of composition fades into near-black low-detail negative space for website headline overlay. Deep charcoal blue and petrol-green shadows, analog film grain, editorial lens, photographic realism, understated science journal art direction. Dark edges. No patient, no human, no UI, no lines or text, no logos, no words, no watermark. This is illustrative, not a device advertisement.

> Cinematic wide 3:2 original website background for a brain MRI research chapter about comparing models on the same data. On the LEFT two-thirds, depict a single sculptural stack of five thin, parallel floating axial brain MRI planes, stepped along a diagonal into depth, viewed at three-quarter angle. Each layer has credible grayscale brain-slice texture and thin frosted glass edges, lit with soft silvery cyan and very understated green light. The RIGHT third fades smoothly to dark muted blue-black with room for large white overlay text. Deep black studio, restrained optical glow, very high contrast black and silver, scientific editorial visual, with volume and fine believable imaging detail. One subject, no interface, no captions, no annotations, no logo, no words, no people. This is illustrative.

Codex generated two light-background illustrations with the built-in ImageGen tool for the Research and Model Comparison sections.

> Create an original high-end editorial photograph for a white scientific research website. Wide landscape 3:2 photograph. One unbranded modern MRI scanner and examination bed in a bright minimal imaging room, photographed in three-quarter front view at eye level, scanner bore and table centrally framed with breathing room on all sides. The metal gantry shell is pale warm off-white and satin silver, with realistic materials. Floor and background are light warm gray and ivory with soft daylight, faint sage-blue tint inside the MRI bore, clean visual lines and delicate contact shadows. Distinct visible object silhouette against light wall, magazine-quality clinical architecture photography, realistic and understated, asymmetric architectural lines but subject entirely legible, no dark corners or neon, no text, no logos, no people. Fill the frame but avoid edge cropping of the gantry. This is illustrative artwork.

> Create an original wide landscape 3:2 museum-quality editorial product photograph-style illustration for the light section of an MRI research website. A centered sculptural stack of four transparent glass MRI slice plates, arranged in clearly spaced parallel layers and seen in 3/4 view. Each plate carries a convincing dark slate gray and sage gray axial brain MRI imprint, with the surrounding glass translucent. The surfaces and thin rims catch natural window daylight, with delicate shadows on matte warm-white paper below. Warm ivory / pale mist-gray background across the entire image. All plates have breathing room around them, an uncluttered medical journal aesthetic with realistic glass and believable axial anatomy. Dark enough to read the brain texture, background stays light, no glow, no neon, no black background, no text, no logos, no people.

## 2026-12-09 — Data Engineering, Leakage Audit (E01), Frozen Splits & Custom CNN

- **Scope:** Data & ML Engineering modules (Phases 0–4 + Custom CNN & E05 training/aggregation framework).
- **Environment Setup:** Created Python `3.11.15` `.venv` with `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4` (macOS Intel `x86_64`, `mps=True`, `cuda=False`) and pinned `requirements.txt`.
- **Verification & Bugs Caught:**
  1. **MATLAB HDF5 Transpose Fix:** Inspecting `1.mat` against `cjdata.tumorBorder` revealed `h5py` reads `(W, H)` column-major arrays transposed; fixed via `.T` in `src/data/convert_figshare.py`, later confirmed visually by `d=0` pHash match between Kaggle `Tr-gl_1004.jpg` and Figshare `1867.png`.
  2. **Pillow 13 16-bit PNG Fix:** `Image.fromarray(..., mode="I;16")` raised `Invalid mode for data type` under Pillow `13.0.0`; fixed to `Image.fromarray(img_u16)` which preserves `I;16` bit-exactly.
  3. **pHash Threshold Selection (`T=4` vs `T=6`):** Sweeping `T ∈ {2, 4, 6, 8, 10}` revealed transitive chaining at `T=6` (`max_cluster_size=182`, `64` Kaggle label conflicts, `64.75%` test leaked). Switched primary threshold to `T=4` (`max_cluster_size=28`, `26` Kaggle label conflicts, `44.56%` test leaked) while keeping the full sweep in `e01_phash_sweep.csv`.
  4. **Sweep Plot Filter Fix:** Fixed `e01_phash_threshold_sweep.png` left panel so it filters `dataset == "kaggle"` rather than plotting Kaggle and Figshare together.
- **Executed Verifications:**
  - `python -m src.data.convert_figshare --config configs/audit.yaml`: `3,064` Figshare `.mat` converted (`0` corrupt).
  - `python -m src.data.inventory --config configs/audit.yaml`: `10,264` rows inventoried (`0` corrupt).
  - `python -m src.data.deduplication --config configs/audit.yaml`: generated `leakage_report.md`, `dataset_summary.json`, and 5 EDA/E01 figures.
  - `python -m src.data.splitting --config configs/audit.yaml`: generated 7 frozen split CSVs + `splits_hashes.json`.
  - `python -m src.data.preprocessing --config configs/cnn.yaml`: cached `10,264` `224x224` float16 `.npy` files and computed `norm_stats.json` strictly on `train` splits.
  - `pytest -v`: `18/18` tests passed (`test_dedup.py`, `test_splits.py`, `test_preprocessing.py`, `test_models.py`).
  - `python -m src.training.train_cnn ... --overfit-test 64 --device mps`: reached `1.0000` accuracy and `1.0000` macro-F1 at epoch `35`.
  - 1-epoch pipeline smoke test into `/tmp/brainscan_smoke` (cleaned up afterward): verified checkpointing, `model.eval()` + `torch.no_grad()` single-pass test evaluation, predictions CSV, and metrics JSON.
  - Executed `notebooks/01_eda.ipynb` and `notebooks/02_leakage_audit.ipynb`.

### Transfer learning and held-out analysis

- AI assisted with the two-stage ResNet18 and MobileNetV2 training code, matched evaluation, Grad-CAM and occlusion, and the robustness sweeps.
- The transfer runs use the reviewed Figshare patient grouping and the frozen Kaggle duplicate grouping. Full study results are generated from held-out predictions once the configured runs complete.

### Project completion audit and research demo

- AI compared the repository and locally available artifacts with project document v2.0. It integrated the existing E06 runner, implemented the FastAPI and React workspace integration, added tests, and drafted the evidence-linked research report.
- E06 was reproduced using the frozen Kaggle grouping. E09 fitted parameters on the validation partition of the local Figshare CNN and recorded both the improvement in Brier score and the increase in held-out ECE.
- The local demo checkpoint was associated with the older run metadata after checking the configuration, class order, best epoch, validation score, and frozen split and predictions checksums. The grouped benchmark numbers still come directly from the transfer result files.
- The project report records which experiment coverage is supported by saved artifacts and which deliverables still require additional runs or review.
- The first E05 pair reused one configuration, fold index, and seed across the two frozen split regimes. Both metrics were published with the corresponding manifest, checkpoint, and prediction hashes. The remaining Custom CNN E05 runs were started with epoch-level checkpoint recovery.

### Updated plan and tumour-presence check

- AI checked the original guide against the repository and drafted the [working project plan](project_plan.md). The audit flagged the guide's Figshare best-model requirement and the Custom CNN-only scope of the running E05 batch.
- AI implemented the fixed-checkpoint Kaggle border and centre masking check and the binary tumour-presence evaluation. The evaluation reused the grouped test manifest and installed validation-derived calibration and screening parameters without fitting them again.

### Optional and future experiments

- AI implemented the ResNet18 Figshare E05 follow-up, EfficientNet-B0 support, and optional experiments for segmentation, reconstruction-based anomaly detection, generative augmentation and a small Vision Transformer.
- The optional workflows were smoke-tested before launching full-fold pilots. The matched ResNet18 and EfficientNet-B0 GPU jobs were queued after the active Custom CNN E05 batch. The full results were pending when the jobs were queued.

### Completion audit

- AI checked the completed E05, EfficientNet-B0 and five full-fold pilot receipts and published portable summaries. The report and working plan record the completed runs, the differing held-out memberships and the remaining dependencies on external data and original artifacts.
- AI regenerated held-out failure analysis for the local Figshare transfer checkpoints and added patient-group bootstrap intervals for all three demo checkpoints. Model Lab displays the saved split comparison, reliability charts and representative failure overlays.
