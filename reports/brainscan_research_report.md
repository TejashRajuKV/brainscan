# BrainScan AI research report

**Research prototype — not for clinical use.**

## Abstract

BrainScan AI studies how duplicate images and related slices affect evaluation of brain tumour classifiers. The duplicate audit found a training match for 713 of 1,600 images in the official Kaggle test folder at the primary hash threshold. The grouped benchmark covers Custom CNN, ResNet18, and MobileNetV2. Both pretrained backbones achieved higher mean macro-F1 than the original scratch CNN. The measured change in model performance between grouped and image-level evaluation (E05) still requires the complete control runs. [Dataset audit](../results/tables/dataset_summary.json) · [Per-run benchmark](../results/tables/transfer_per_run.csv)

## Research question and datasets

How much does the evaluation change when related images stay together, and how reliable are the resulting predictions? Figshare contains 3,064 contrast-enhanced MRI slices from 233 recorded patient IDs, three tumour classes, and tumour masks. Kaggle v2 contains 7,200 images across four classes and has no patient IDs. Both source licences are recorded as CC BY 4.0. The primary audit found 2,752 cross-dataset candidate pairs, so evaluation across the two sources requires an overlap-removal protocol. [Dataset card and audit summary](../results/tables/dataset_summary.json) · [Threshold sweep](../results/tables/e01_phash_sweep.csv) · [Cross-dataset matches](../results/tables/e01_cross_dataset_overlap.csv)

## Related work

Yagis et al. showed that slice-level splitting could inflate test accuracy in 2D CNN studies of Alzheimer's and Parkinson's MRI. Their study motivates subject-level separation in this project. Their reported effects came from other tasks and cohorts. [Yagis et al., Scientific Reports](https://pubmed.ncbi.nlm.nih.gov/34799630/)

Selvaraju et al. introduced Grad-CAM, which uses class-specific gradients at a convolutional layer to produce a coarse attribution map. BrainScan evaluates these maps against annotated tumour masks and two baselines. [Selvaraju et al., ICCV](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf)

## Methods

The audit combines file hashes, decoded grayscale hashes, and perceptual hash matching. The study used frozen reviewed patient groups on Figshare and duplicate groups on Kaggle. Images are resized to 224 × 224. Augmentation is restricted to training and normalization either uses training-only estimates for the scratch CNN or ImageNet constants for the pretrained backbones. Checkpoints are selected by validation macro-F1. The transfer study uses five Figshare folds, one Kaggle split, and seeds 42, 123, and 2026. The paired E03 analysis resamples patient or duplicate groups with matching test image IDs. [Audit procedure](../experiments/leakage/leakage_report.md) · [Split checksums](../data/manifests/splits_hashes.json) · [Run coverage](../results/tables/transfer_coverage.csv) · [Paired intervals](../results/tables/e03_resnet18_paired.csv)

## Model comparison

Values are mean ± sample standard deviation, formatted as percentages, across the saved fold/seed runs. The runs on Kaggle repeat one split. These standard deviations describe run variation. Per-run grouped bootstrap intervals and paired E03 intervals are available separately.

| Dataset | Model | Runs | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Figshare | Custom CNN | 15 | 84.77 ± 4.55 | 83.47 ± 4.69 |
| Figshare | ResNet18 | 15 | 93.64 ± 2.02 | 92.80 ± 2.40 |
| Figshare | MobileNetV2 | 15 | 93.48 ± 1.75 | 92.76 ± 2.07 |
| Kaggle | Custom CNN | 3 | 90.06 ± 2.95 | 90.03 ± 2.84 |
| Kaggle | ResNet18 | 3 | 97.86 ± 0.35 | 97.86 ± 0.35 |
| Kaggle | MobileNetV2 | 3 | 97.57 ± 0.26 | 97.57 ± 0.26 |

[Per-run scores and bootstrap intervals](../results/tables/transfer_per_run.csv) · [Class metrics](../results/tables/transfer_per_class.csv) · [Parameter, size and device-specific latency results](../results/tables/e04_performance_and_cost.csv)

For example, at Kaggle seed 42 the paired ResNet18-minus-CNN macro-F1 difference was 7.42 percentage points, with a grouped bootstrap interval of 5.19 to 9.86 points. Other intervals are reported per fold and seed. Confusion matrices support class-level inspection. The demo training history records a standalone CNN checkpoint and belongs to a different run than the grouped comparison table. [Paired results](../results/tables/e03_resnet18_paired.csv) · [Confusion matrices](../results/figures/) · [Demo training history](../results/tables/demo_training_history.json)

## Experiments E01–E09

| Experiment | Evidence and status |
| --- | --- |
| E01 · Duplicate and leakage audit | Verified dataset inventories, threshold sweep, patient and duplicate grouping, original Kaggle train/test overlap, and cross-dataset overlap. [Audit report](../experiments/leakage/leakage_report.md) |
| E02 · Custom CNN | Grouped benchmark rows for both datasets in the [published per-run table](../results/tables/transfer_per_run.csv). The complete study predictions and checkpoint set could not be verified from the main checkout. |
| E03 · ResNet18 | Matched performance deltas and within-run intervals. [Paired results](../results/tables/e03_resnet18_paired.csv) |
| E04 · MobileNetV2 | Accuracy, macro-F1, parameter count, checkpoint size and latency from matching splits. [Performance and cost](../results/tables/e04_performance_and_cost.csv) |
| E05 · Split inflation | The matched Figshare CNN pilot at fold 0, seed 42 yielded 83.28% image-level and 81.31% grouped test macro-F1. The image-level result was 1.96 percentage points higher using unrounded values. This one comparison uses different test memberships under the two split regimes. The full CNN batch is in progress. The original guide also calls for both Figshare split types for the best model. [Paired pilot](../results/tables/e05_split_pilot.csv) · [Resumable runner](../experiments/leakage/run_e05_cnn.py) · [Project plan](../docs/project_plan.md) |
| E06 · Shortcut learning | On the grouped Kaggle test split, logistic regression with image metadata reached 70.77% balanced accuracy and 0.8785 macro ROC-AUC. The fixed Kaggle CNN was also tested with the centre masked and with the border masked. The masking check measures sensitivity to those interventions. It does not isolate the origin of predictive signals because the fixed-width border can contain anatomy and masking changes the input distribution. [Metadata results](../results/tables/e06_metadata_baseline.csv) · [Image masking results](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json) |
| E07 · Grad-CAM and occlusion | Saved summary reports analysis coverage for all enabled runs. Across Figshare, mean Grad-CAM energy inside masks was 2.80% for CNN, 4.40% for ResNet18, and 4.53% for MobileNetV2. The random and centre baselines were 1.69% and 5.68%. [Overlap results](../results/tables/e07_mask_across_runs.csv) · [Coverage](../results/tables/heldout_analysis_coverage.csv) |
| E08 · Robustness | The report records perturbation results for all 54 runs. At the strongest reported blur setting, Figshare macro-F1 dropped by 56.00 points for CNN and 29.42 points for ResNet18. [Robustness curves](../results/figures/e08_robustness_across_runs.png) · [Source table](../results/tables/e08_robustness_across_runs.csv) |
| E09 · Calibration | The original CNN was checked with three seeds on one Figshare fold. Test ECE rose from 3.78% to 4.38% at seed 42, fell from 9.78% to 4.26% at seed 123, and changed from 5.63% to 5.62% at seed 2026. Brier score fell for seeds 42 and 123 and rose slightly for seed 2026. The seed-42 threshold accepted 87.77% of test cases with 88.48% accuracy among accepted cases. [Seed 42](../results/tables/e09_figshare_cnn_patient_reviewed_s42_f0.json) · [Seed 123](../results/tables/e09_figshare_cnn_patient_reviewed_s123_f0.json) · [Seed 2026](../results/tables/e09_figshare_cnn_patient_reviewed_s2026_f0.json) · [Demo risk–coverage curve](../results/figures/e09_risk_coverage_figshare_cnn_patient_reviewed_s42_f0.png) |

## Tumour presence on held-out Kaggle slices

The grouped Kaggle Custom CNN at fold 0, seed 42 was evaluated by collapsing its four predicted labels into tumour present and no tumour. On all 1,029 slices, it detected 742 of 772 positive slices and incorrectly flagged 19 of 257 negative slices. That gives 96.11% sensitivity and 92.61% specificity. With the existing image screen and confidence threshold, sensitivity among accepted slices was 97.57% and specificity was 93.89%. The system still missed 16 accepted positive slices and flagged 14 accepted negative slices. It abstained on 113 positive and 28 negative slices. These are internal slice-level results. Kaggle has no patient identifiers to verify patient independence. [Binary and masking results](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json)

Four-class balanced accuracy was 87.08% on full images, 25.00% on border-only images and 66.37% on centre-only images. The border-only macro ROC-AUC was 0.700, so the border scores retained some ranking signal even though hard predictions were at chance. Masking can remove anatomy as well as acquisition cues, so the drop has multiple possible causes. [Masking protocol and run provenance](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json)

## Explainability, robustness, and failure analysis

Across the Figshare benchmark, Grad-CAM had more mean energy inside the annotated masks than random maps and less than a centre-biased baseline. Both baselines matter because a coarse heatmap can overlap structures for positional reasons. Perturbation results show high sensitivity to blur. [Mask results](../results/tables/e07_mask_across_runs.csv) · [Robustness by run](../results/tables/e08_robustness_per_run.csv) · [Per-class metrics](../results/tables/transfer_per_class.csv)

For the local Figshare CNN, the most frequent error was glioma predicted as meningioma, with 33 cases. The highest-confidence error for each true class was inspected against the training pHashes and recorded label conflicts. None of those three examples had a training image within four pHash bits or a recorded label conflict. The overlays are available for review, and the archive for the full three-model study is still needed. [Confusion pairs](../results/explainability/figshare_cnn_demo/confusion_pairs.csv) · [Error audit](../results/explainability/figshare_cnn_demo/error_audit.csv) · [Example index](../results/explainability/figshare_cnn_demo/examples.csv)

## Demo and acceptance checklist

| Project phase | Status |
| --- | --- |
| 0–4 · Setup, data, audit, frozen splits, pipeline | Implemented and locally tested. [Repository reproduction](../README.md) |
| 5–6 · CNN and transfer models | Grouped benchmark complete in saved tables. Full raw run bundles and pretrained weights are required for local reproduction of every published result. |
| 7 · Research experiments | E06 metadata and fixed-checkpoint image checks, E08 robustness, and E09 calibration for installed checkpoints are available. The full E05 performance comparison and wider E09 replication remain open. [Working plan](../docs/project_plan.md) |
| 8 · XAI | Aggregate outputs and code available. Case overlays and the error audit are available for the local Figshare CNN. The original study archive would extend that review to the other checkpoints. |
| 9 · App | FastAPI, React workspace, prediction, Grad-CAM, occlusion, Model Lab and Dataset Lab are implemented. The workspace supports model comparison, batch prediction, privacy-preserving browser uploads and research report export. The available models depend on the installed checkpoints. [Demo setup](../README.md#local-research-demo) |
| 10 · Delivery | This report records verified evidence and unfinished requirements. The [walkthrough slides](BrainScan_Research_Walkthrough.pptx) and [demo video](BrainScan_Demo.mp4) are ready for team review. Final submission and team walkthroughs remain open. |

## Limitations and conclusion

The experiments use 2D public-research slices with no external clinical validation. Kaggle patient separation cannot be checked without patient identifiers. The datasets overlap, and label quality was not independently verified by clinicians. Grad-CAM is a post hoc attribution. The optional image screen has preliminary evidence from a small set of proxy controls. The duplicate audit establishes considerable leakage risk in the original Kaggle split. The full E05 comparison is required to estimate the performance effect of the split choice.

AI assisted with implementation, testing, and report drafting. The team should review the underlying evidence and follow its institution's disclosure requirements. [AI assistance log](../docs/ai_log.md)

## Reproduction and provenance

Use the [repository commands](../README.md), [frozen split hashes](../data/manifests/splits_hashes.json), [model configs](../configs/), and [source result tables](../results/tables/). The [results notebook](../notebooks/03_results.ipynb) reads the saved tables. The [failure analysis notebook](../notebooks/04_error_analysis.ipynb) displays the case-level evidence. Checkpoint files and raw dataset images are kept outside Git.
