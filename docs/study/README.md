# Seven-model MRI study

16 December 2026 · Final Project · Research use only

The same frozen split supplied 2,035 training, 407 validation and 408 test images. The app now averages probabilities from all three seeds. The original single-seed tables measure variation from retraining on the same split. They do not provide new independent test cases.

## Which model performed best?

[Full-set accuracy by dataset](accuracy_by_dataset.csv) uses seed 42 with the toggle off. It includes images that would be rejected in the app.

| Model | Internal | External A | External B |
|---|---:|---:|---:|
| CNN | 83.82% | 57% | 34% |
| ResNet18 | 95.59% | 65% | 42% |
| MobileNetV2 | **97.06%** | 60% | 34% |
| ConvNeXt V2 Tiny | 96.08% | **73%** | 46% |
| MedViT V2 | 93.63% | 68% | **48%** |
| MobileNetV4 Medium | 96.08% | 52% | 27.5% |
| DINOv3 ConvNeXt Tiny | 94.85% | 71% | 46% |
| Ensemble | 96.57% | 67.5% | 40.5% |

Each external cohort contains 50 images per class. Both use BraTS 2023 GLI and MEN for glioma and meningioma and IXI T1 controls. A uses OpenNeuro ds006248 for pituitary. B uses a fresh selection including [Pandit et al.](https://doi.org/10.6084/m9.figshare.27894084) for pituitary. The pituitary source changed, so the difference between cohorts cannot be attributed to the model alone. Masks guided slice selection where available and were excluded from classifier inputs. This evaluates classification of selected slices.

The B selection excluded exact and close perceptual matches to Kaggle, A and prior selections, checking reflections and 180-degree rotation. These checks cannot establish patient independence. Class and data source are linked. Both cohorts were used for exploratory comparisons. Confirm choices on unseen cases before drawing conclusions about generalization.

## Tables and units

- [Three training seeds](three_seed_summary.csv) reports mean accuracy, sample standard deviation and mean macro F1 on the internal test. [Checkpoint audit](checkpoints.csv) includes epoch, SHA-256 and four replay checks per run. MobileNetV2 averaged 96.90% accuracy.
- External A includes [four-class results](external_a/comparison.csv), [confusion counts](external_a/confusion.csv), [screening](external_a/screening.csv) and an [initial two-class comparison](cross_dataset.csv) for pituitary and controls.
- External B includes [all 42 individual model evaluations](external_b/metrics.csv), [three-seed means and sample deviations](external_b/average.csv) and [paired corrections and regressions](external_b/paired_changes.csv). MedViT averaged 49.50% before and 61.17% after foreground matching. These are separate predictions averaged as metrics.
- [Robustness](robustness.csv) covers the 408 test images at baseline and 21 settings of Gaussian noise, brightness, rotation, JPEG quality, Gaussian blur and contrast. Drop is clean accuracy minus altered accuracy. Flip is the fraction changing predicted class. Noise uses the image ID for deterministic sampling.
- [Preprocessing](preprocessing/comparison.csv), [per-class counts](preprocessing/classes.csv) and [confusion matrices](preprocessing/confusion.csv) compare baseline, foreground Z-score, percentile stretch, histogram matching, CLAHE and horizontal-flip test-time augmentation (TTA) on the internal set and B. TTA averages original and flipped logits. Histogram and intensity references come from training. Paired p-values are exploratory and unadjusted. The original experiment screened transformed views except for TTA and retained the original calibration.
- [Application calibration](app_calibration.csv) measures the current workflow. The app screens the original before either mode. Both modes passed 403/408 internal and 192/200 external B images. The separate Z-score profile uses only the 396 passing validation slices. Each model uses temperature scaling and a cutoff of at least 60%. The ensemble additionally needs five votes. ECE uses ten equal-width bins on all passing images. Lower expected calibration error and negative log likelihood (NLL) are preferable. Raw ensemble scores average calibrated members before the final temperature. Original uses the default temperature and cal uses the selected profile.

Accuracy, recall, coverage and F1 are fractions except in the external_b folder and application calibration table, which use percentages. Columns ending in pp and ECE use percentage points. Confusion rows give true classes and columns give predicted classes.

**External confidence remains unreliable.** With Z-score off the ensemble showed 86/200 external B predictions and got 40 right. With Z-score on it showed 70 and got 48 right. Those 70 averaged 96.74% confidence with only 68.57% accuracy. Withholding more cases changes the population being scored. Keep the experimental option off by default.

## Reproduce checks

Use Python 3.11 with the full research requirements and backend dependencies from the repository root. The app setup is described in the [main README](../../README.md). The aggregate table tests run without MRI files.

```bash
python -m pytest -q tests/test_mri_study.py
python verify_models.py
python -m experiments.mri_study paired.csv
python -m experiments.mri_study methods.csv --suite methods
python -m experiments.mri_study robustness_replay.csv --suite stress
```

The [replay script](../../experiments/mri_study.py) verifies the selected weights and writes a new CSV with individual top-choice metrics before screening. It reads the fixed test set by default. Add `--models cnn` for a short run. Supply `--manifest cohort.csv` for prepared PNG or JPEG slices with columns `id,path,label`. Paths are relative to that CSV. Labels are glioma, meningioma, notumor and pituitary. Histogram matching also requires the original training images.

Use `--seed 123` or `--seed 2026` with `--weights DIRECTORY` containing the corresponding best checkpoints named `kaggle_MODEL_unique_clean_sSEED_f0_best.pt`. Run `python verify_models.py --all-seeds` for the weights from GitHub Releases. Raw data, participant identifiers and individual external predictions are excluded. Exact external replay needs the original prepared samples. The [calibration script](../../experiments/fit_zscore.py) can fit a new profile from the internal validation set without overwriting the shipped profiles.

See the [original comparison with BrainScan and published studies](../Final_Project_Comparison.md) for the earlier release and caveats about grouping.
