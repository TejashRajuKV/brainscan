# BrainScan AI review follow-up

**Research prototype · not for clinical use.**

## App changes

- **Image screening.** The screen fits a regularized distance model on training slices. A cutoff derived from validation slices governs rejection. The held-out check used an independent MRI partition and 20 bundled non-MRI example images for each track. Figshare rejected **19/20 controls** and **40/613 MRI slices**. Kaggle rejected **18/20 controls** and **63/1,029 MRI slices**. These controls give an initial check and do not represent the range of out-of-distribution images or different MRI protocols. [Figshare evaluation](../results/tables/image_screen_figshare.json) · [Kaggle evaluation](../results/tables/image_screen_kaggle.json)
- **Comparison.** The workspace sends one image for the selected dataset track and shows scores and Grad-CAM for every locally installed checkpoint. Unavailable checkpoints show a status in the corresponding card. Demo checkpoints trained by the follow-up batch have their own provenance and scores. The published model comparison remains in Model Lab.
- **Batch and export.** The workspace processes up to 20 PNG or JPEG files per batch and records per-file errors. The downloadable CSV includes names, model predictions, probabilities and confidence flags. It is generated in the browser.
- **Privacy.** The browser removes PNG ancillary metadata while preserving image samples and re-encodes JPEG to PNG before upload. It sends a generic filename. The local server uses uploads for the current request and does not retain them. Identifying text visible in pixels must be removed before upload. Direct API clients are responsible for stripping metadata before sending the request.

## Evaluation results

### Cross-dataset transfer

The frozen Figshare checkpoints were evaluated on Kaggle's three shared tumour classes. Candidate groups were excluded if the original overlap audit, an exact file-hash match, or a direct pHash match within four bits linked a member to any Figshare image. This removed **1,846** of **5,400** shared-class images. The test set contained **3,554** images in **2,763** duplicate groups. Intervals resample those groups. Remaining matches below the sensitivity of the audit and source differences are possible. [Custom CNN evaluation](../results/tables/cross_figshare_cnn_s42_f0.json) · [ResNet18 evaluation](../results/tables/cross_figshare_resnet18_s42_f0.json) · [MobileNetV2 evaluation](../results/tables/cross_figshare_mobilenetv2_s42_f0.json)

| Figshare checkpoint | Accuracy on Kaggle | Macro-F1 on Kaggle | Macro-F1 95% interval |
| --- | ---: | ---: | ---: |
| Custom CNN | 71.10% | 70.88% | 68.91–72.71% |
| ResNet18 | 86.47% | 86.32% | 84.85–87.85% |
| MobileNetV2 | 89.34% | 88.60% | 87.17–90.12% |

| Shared class | Test images | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 1,460 | 97.01% | 60.00% | 74.14% |
| Meningioma | 1,113 | 61.31% | 63.07% | 62.18% |
| Pituitary | 981 | 63.01% | 96.74% | 76.32% |

### Subgroups

All **3,064** Figshare MATLAB files were inspected. The available fields were patient ID, pixels, class label, tumour border, and tumour mask. They provide no reliable spatial slice position. The Kaggle inventory has no comparable position field. A separate analysis reports class recall and counts by square versus non-square image geometry on the de-overlapped test set. Geometry may reflect collection differences. [Figshare metadata inventory](../results/tables/review_slice_metadata.json) · [Geometry results](../results/tables/cross_figshare_cnn_s42_f0_geometry.csv) · [Grouped benchmark class metrics](../results/tables/transfer_per_class.csv)

### Ablations and compute reporting

The matched Figshare pilot uses one frozen fold, seed 42, a 12-epoch cap and a shared ResNet18 training recipe. Its controls are ImageNet versus random initialization, a five-percent crop from each edge versus the full field of view, and 99.5th-percentile versus maximum scaling. A MobileNetV2 run uses the same fold and budget for the demo. The batch trains each arm separately and saves a receipt with the actual epoch count, elapsed training and validation time, hardware, and sample-level predictions. Historic receipts retain unknown timing as blank. [Ablation runner](../experiments/run_review_ablations.py) · [Archived training compute](../results/tables/review_training_compute.csv) · [Published parameter, size and inference results](../results/tables/e04_performance_and_cost.csv)

Each arm completed **12 epochs** on the RTX 3050. The MobileNetV2 demo uses locally available ImageNet V2 weights. The published comparison uses V1. Wall-clock times include the effect of concurrent jobs on this laptop. [Follow-up training receipts](../results/tables/review_training_ablations.csv)

| Training arm | Figshare test macro-F1 | Best epoch | Training and validation |
| --- | ---: | ---: | ---: |
| ResNet18, ImageNet reference | 89.24% | 6 | 380 s |
| ResNet18, random initialization | 86.15% | 12 | 497 s |
| ResNet18, 5% margin crop per edge | 89.55% | 11 | 311 s |
| ResNet18, maximum intensity scaling | 86.56% | 9 | 312 s |
| MobileNetV2, ImageNet V2 | 90.26% | 5 | 710 s |
| Custom CNN, matched budget | 79.57% | 10 | 692 s |

The paired macro-F1 differences against pretrained ResNet18 were **−3.09 points** for random initialization, **+0.31 points** for cropping, and **−2.68 points** for maximum scaling. All patient-group bootstrap intervals include zero. The runs share one fold and seed, so the results leave the size of each effect uncertain. [Paired ablation results](../results/tables/review_ablation_paired.csv)

### Grad-CAM randomization

For the Figshare Custom CNN, the analysis held each trained prediction's target class fixed across the original, reset-head, and fully reset networks. On **36** held-out slices, median rank correlation with the trained heatmap was **0.361** after resetting the head and **0.042** after resetting all weights among the **28** cases with defined correlations. Eight fully randomized heatmaps were flat. [Summary](../results/tables/gradcam_randomization_figshare_cnn_s42_f0.json) · [Per-slice results](../results/tables/gradcam_randomization_figshare_cnn_s42_f0.csv)

For the follow-up ResNet18, median rank correlation was **0.194** after resetting the head and **−0.228** after fully resetting the model, with **14** flat heatmaps after the full reset. These checks measure sensitivity to learned weights. Anatomical validity requires separate evidence. [ResNet18 randomization summary](../results/tables/gradcam_randomization_figshare_resnet18_s42_f0.json)

For MobileNetV2 the corresponding median correlations were **−0.186** for resetting the head and **0.086** for resetting all weights. Both estimates used all 36 sampled images. [MobileNetV2 randomization summary](../results/tables/gradcam_randomization_figshare_mobilenetv2_s42_f0.json)

### Selective prediction

For the Figshare Custom CNN at its validation-derived threshold, the confidence rule accepted **87.77%** of held-out slices at **11.52%** error among accepted predictions. With the image screen applied first, coverage was **81.57%** and error among accepted predictions was **11.40%**. The workspace links the figures to the exact checkpoint and active screen parameters. [Calibration and threshold results](../results/tables/e09_figshare_cnn_patient_reviewed_s42_f0.json) · [Confidence-only risk–coverage curve](../results/tables/e09_risk_coverage_figshare_cnn_patient_reviewed_s42_f0.csv)

For the follow-up ResNet18, the confidence rule accepted **89.56%** with **6.38%** error among accepted predictions. With the image screen applied first, coverage was **83.20%** and error among accepted predictions was **6.86%**. [ResNet18 calibration and threshold results](../results/tables/e09_figshare_resnet18_patient_reviewed_s42_f0.json)

For MobileNetV2, the confidence rule accepted **90.38%** with **5.60%** error among accepted predictions. With the image screen applied first, coverage was **84.50%** and error among accepted predictions was **5.98%**. The screen reduced coverage for every model on these held-out scans. [MobileNetV2 calibration and threshold results](../results/tables/e09_figshare_mobilenetv2_patient_reviewed_s42_f0.json)

The screened curves use all held-out slices as the coverage denominator. [Custom CNN screened curve](../results/tables/e09_screened_risk_coverage_figshare_cnn_patient_reviewed_s42_f0.csv) · [ResNet18 screened curve](../results/tables/e09_screened_risk_coverage_figshare_resnet18_patient_reviewed_s42_f0.csv) · [MobileNetV2 screened curve](../results/tables/e09_screened_risk_coverage_figshare_mobilenetv2_patient_reviewed_s42_f0.csv)
