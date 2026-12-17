# Seed 42 workspace audit

The seven classifiers and their original training outputs are unchanged. This local audit measures screening, temperature scaling and selective prediction for the Final Project API. It does not demonstrate performance on unseen patients or clinical images.

## Ensemble outcomes

| Outcome | Images | Previously correct | Previously incorrect |
|---|---:|---:|---:|
| Accepted | 369 | 367 | 2 |
| Below calibrated cutoff | 28 | 19 | 9 |
| Fewer than five models in agreement | 6 | 4 | 2 |
| Outside image profile | 5 | 4 | 1 |
| Total | 408 | 394 | 14 |

The original average classified 394/408 correctly (96.57%). The updated ensemble accepted 369/408 (90.44% coverage) and got 367/369 accepted labels right (99.46%). All accepted classes matched the prior average. The system withheld 12 previous errors and 27 correct answers. The two remaining errors were Tr-pi_541.jpg and Te-me_169.jpg. The latter received a 99.98% top score despite disagreeing with its reference label.

Coverage varies by reference label. It was 151/165 for glioma, 87/105 for meningioma, 46/46 for no tumour and 85/92 for pituitary. Four of five appearance rejections were meningioma. The test set is small and the split cannot guarantee patient independence.

## Method

- Fitted a 113-feature spatial intensity and texture profile with Ledoit–Wolf covariance on the 2,035 training images. The cutoff is the 97.5th percentile of squared Mahalanobis distance on 407 validation images. The colour guard rejects a mean RGB channel spread above 4 after resizing to 128 pixels per side. The maximum observed on training was 3.46. The guard was added after inspecting the control failures. A separate pass confirmed it excluded no additional validation or test images and reproduced the same five screened test IDs.
- Fitted one scalar temperature per model to minimize validation negative log likelihood on the 396 validation images that passed the screen. The ensemble averages all seven scaled distributions before applying its own fitted temperature. Individual abstentions do not remove members from the mean. The raw-vs-scaled ensemble comparison includes both calibration steps.
- Each cutoff is the larger of 60% and the tenth percentile of that output's top validation scores. The ensemble also needs five of seven top choices to match its winner. A confidence or disagreement rejection hides the affected label, distribution and heatmap. These operating points are research choices.
- On all 403 test images passing the screen, before confidence rejection, ensemble expected calibration error (15 equal-width bins) fell from 0.04903 to 0.01798. Mean negative log likelihood fell from 0.12176 to 0.09045. Individual-model ECE improved for two of seven models and worsened for five. The validation partition was also used for model selection. Calibration and rejection require independent validation on new data.
- The 25 local scikit-image PNG/JPEG controls (excluding the phantom) are convenience examples. The completed screen rejected all 25 originals and 22 of 25 grayscale conversions. The grayscale versions of color.png, rocket.jpg and hubble_deep_field.jpg passed. These are paired development checks, not 50 independent examples. The screen cannot verify modality, anatomy or scan quality.

## Files

[Original replay](replay.csv) · [Original mismatches](mismatches.csv) · [Per-model summary](reliability_summary.csv) · [Screened responses](screened_predictions.csv) · [Control cases](controls.csv) · [Fitted parameters](../../configs/reliability_s42.json)

Run instructions are in the [project README](../../README.md). The archived original replay predates screening. The current audit script writes separate screened outputs.
