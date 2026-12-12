# BrainScan AI research report

**Research prototype — not for clinical use.**

## Abstract

BrainScan AI studies how duplicate images and related slices affect evaluation of brain tumour classifiers. The duplicate audit found a training match for 713 of 1,600 images in the official Kaggle test folder at the primary hash threshold. The grouped benchmark covers Custom CNN, ResNet18, and MobileNetV2. Both pretrained backbones achieved higher mean macro-F1 than the original scratch CNN. The complete E05 comparison found mean image-level macro-F1 gains of 0.63 percentage points for the Figshare CNN, 3.40 for the Kaggle CNN, and 4.68 for Figshare ResNet18. The difference depends on the model and dataset, and the two split regimes hold out different images. [Dataset audit](../results/tables/dataset_summary.json) · [Per-run benchmark](../results/tables/transfer_per_run.csv)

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
| E02 · Custom CNN | Verified all 18 original grouped runs across Figshare and Kaggle, including the held-out predictions and matching checkpoints. [Archive inventory](../results/tables/grouped_benchmark_archive.csv) · [Published per-run table](../results/tables/transfer_per_run.csv) |
| E03 · ResNet18 | Matched performance deltas and within-run intervals. [Paired results](../results/tables/e03_resnet18_paired.csv) |
| E04 · MobileNetV2 | Accuracy, macro-F1, parameter count, checkpoint size and latency from matching splits. [Performance and cost](../results/tables/e04_performance_and_cost.csv) |
| E05 · Split inflation | Completed 39 Custom CNN runs and 30 Figshare ResNet18 runs. See the split comparison below for matched results. |
| E06 · Shortcut learning | On the grouped Kaggle test split, logistic regression with image metadata reached 70.77% balanced accuracy and 0.8785 macro ROC-AUC. The fixed Kaggle CNN was also tested with the centre masked and with the border masked. The masking check measures sensitivity to those interventions. It does not isolate the origin of predictive signals because the fixed-width border can contain anatomy and masking changes the input distribution. [Metadata results](../results/tables/e06_metadata_baseline.csv) · [Image masking results](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json) |
| E07 · Grad-CAM and occlusion | Saved summary reports analysis coverage for all enabled runs. Across Figshare, mean Grad-CAM energy inside masks was 2.80% for CNN, 4.40% for ResNet18, and 4.53% for MobileNetV2. The random and centre baselines were 1.69% and 5.68%. [Overlap results](../results/tables/e07_mask_across_runs.csv) · [Coverage](../results/tables/heldout_analysis_coverage.csv) |
| E08 · Robustness | The report records perturbation results for all 54 runs. At the strongest reported blur setting, Figshare macro-F1 dropped by 56.00 points for CNN and 29.42 points for ResNet18. [Robustness curves](../results/figures/e08_robustness_across_runs.png) · [Source table](../results/tables/e08_robustness_across_runs.csv) |
| E09 · Calibration | The original CNN was checked with three seeds on one Figshare fold. Test ECE rose from 3.78% to 4.38% at seed 42, fell from 9.78% to 4.26% at seed 123, and changed from 5.63% to 5.62% at seed 2026. Brier score fell for seeds 42 and 123 and rose slightly for seed 2026. The seed-42 threshold accepted 87.77% of test cases with 88.48% accuracy among accepted cases. [Seed 42](../results/tables/e09_figshare_cnn_patient_reviewed_s42_f0.json) · [Seed 123](../results/tables/e09_figshare_cnn_patient_reviewed_s123_f0.json) · [Seed 2026](../results/tables/e09_figshare_cnn_patient_reviewed_s2026_f0.json) · [Demo risk–coverage curve](../results/figures/e09_risk_coverage_figshare_cnn_patient_reviewed_s42_f0.png) |

## E05 split comparison

Each pair matches a model, fold index and seed. The held-out images can differ between regimes. Deltas are image-level minus grouped and use unrounded scores.

[Macro-F1 change chart](../results/figures/e05_split_comparison.png)

| Dataset and model | Pairs | Grouped accuracy | Image-level accuracy | Accuracy change | Grouped macro-F1 | Image-level macro-F1 | Macro-F1 change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Figshare Custom CNN | 15 | 85.05% | 85.30% | +0.25 pp | 83.66% | 84.30% | +0.63 pp |
| Kaggle Custom CNN | 3 | 89.21% | 92.68% | +3.47 pp | 89.25% | 92.64% | +3.40 pp |
| Figshare ResNet18 | 15 | 93.44% | 97.60% | +4.16 pp | 92.62% | 97.30% | +4.68 pp |

The 39 CNN runs include three ancillary cleaned official Kaggle runs. The 30 Figshare ResNet18 runs cover both split types across five folds and three seeds. The sample SD of ResNet18’s 15 paired changes was 2.44 pp for accuracy and 2.86 pp for macro-F1. Its class F1 gains were 2.54 pp for glioma, 7.77 pp for meningioma and 3.73 pp for pituitary. The paired differences describe these split protocols and their held-out memberships. [CNN class deltas](../results/tables/e05_leakage_inflation_cnn.csv) · [CNN run receipts](../results/tables/e05_cnn_runs.csv) · [ResNet18 summary](../results/tables/e05_resnet18_figshare_summary.csv) · [ResNet18 run receipts](../results/tables/e05_resnet18_figshare_runs.csv)

## Optional and future experiments

| Experiment | Result |
| --- | --- |
| EfficientNet-B0 | Grouped macro-F1 92.81 ± 2.28% on Figshare (15 runs) and 97.89 ± 0.62% on Kaggle (3 runs on one split). |
| E10 U-Net | Mean held-out Dice 0.402 and IoU 0.313 at 96 × 96 pixels. |
| E11 autoencoder image screening | AUROC 0.845 against proxy controls. The validation threshold rejected 46 of 613 held-out MRI slices and 15 of 20 proxy non-MRI images. |
| E12 VAE and diffusion | Against the matched real-only control, macro-F1 fell by 2.47 pp with VAE augmentation and 7.59 pp with diffusion augmentation. Generator fitting used training slices. Classifier testing used real held-out slices. |
| Vision Transformer | Held-out accuracy 70.15% and macro-F1 53.47% at 32 × 32 pixels. |

The U-Net, autoencoder, VAE, diffusion and ViT each used the full patient-grouped Figshare fold 0 at seed 42. These estimates describe one fold and seed. [Pilot receipts](../results/tables/future_work_figshare.json) · [EfficientNet-B0 summary](../results/tables/efficientnet_b0_summary.csv) · [EfficientNet-B0 run receipts](../results/tables/efficientnet_b0_runs.csv)

## Tumour presence on held-out Kaggle slices

The grouped Kaggle Custom CNN at fold 0, seed 42 was evaluated by collapsing its four predicted labels into tumour present and no tumour. On all 1,029 slices, it detected 742 of 772 positive slices and incorrectly flagged 19 of 257 negative slices. That gives 96.11% sensitivity and 92.61% specificity. With the existing image screen and confidence threshold, sensitivity among accepted slices was 97.57% and specificity was 93.89%. The system still missed 16 accepted positive slices and flagged 14 accepted negative slices. It abstained on 113 positive and 28 negative slices. These are internal slice-level results. Kaggle has no patient identifiers to verify patient independence. [Binary and masking results](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json)

Four-class balanced accuracy was 87.08% on full images, 25.00% on border-only images and 66.37% on centre-only images. The border-only macro ROC-AUC was 0.700, so the border scores retained some ranking signal even though hard predictions were at chance. Masking can remove anatomy as well as acquisition cues, so the drop has multiple possible causes. [Masking protocol and run provenance](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json)

## Explainability, robustness, and failure analysis

Across the Figshare benchmark, Grad-CAM had more mean energy inside the annotated masks than random maps and less than a centre-biased baseline. Both baselines matter because a coarse heatmap can overlap structures for positional reasons. Perturbation results show high sensitivity to blur. [Mask results](../results/tables/e07_mask_across_runs.csv) · [Robustness by run](../results/tables/e08_robustness_per_run.csv) · [Per-class metrics](../results/tables/transfer_per_class.csv)

All three local Figshare checkpoints were reviewed on the 613 held-out slices in fold 0, seed 42. The highest-confidence error for each checkpoint was a meningioma predicted as pituitary. The three pictured errors had no training candidate within four pHash bits and no recorded label conflict. This case review covers the local checkpoints. A separate class table reports precision, recall and F1 with 95% intervals from 2,000 bootstrap draws of reviewed patient groups. [Class intervals](../results/tables/demo_figshare_class_intervals.csv) · [CNN example](../results/figures/failure_figshare_cnn.png) · [ResNet18 example](../results/figures/failure_figshare_resnet18.png) · [MobileNetV2 example](../results/figures/failure_figshare_mobilenetv2.png)

## Demo and acceptance checklist

| Project phase | Status |
| --- | --- |
| 0–4 · Setup, data, audit, frozen splits, pipeline | Implemented and locally tested. [Repository reproduction](../README.md) |
| 5–6 · CNN and transfer models | All 54 original grouped runs have verified epoch histories, predictions and checkpoints. The archived predictions support regeneration of the benchmark tables and figures. [Archive reproduction](../README.md#verified-grouped-benchmark-archive) |
| 7 · Research experiments | E06 metadata and fixed-checkpoint image checks, E08 robustness, and E09 calibration for installed checkpoints are available. The full E05 comparison is complete. Wider E09 replication remains open. [Working plan](../docs/project_plan.md) |
| 8 · XAI | The original archive contains explainability records for all 54 grouped runs and 63 case figures. The three local Figshare demo checkpoints have separate case overlays and error audits. [Archive inventory](../results/tables/grouped_benchmark_archive.csv) |
| 9 · App | FastAPI, React workspace, prediction, Grad-CAM, occlusion, Model Lab and Dataset Lab are implemented. Model Lab includes split comparisons, reliability charts and failure examples. The workspace supports model comparison, batch prediction, browser metadata removal and research report export. The available models depend on the installed checkpoints. [Demo setup](../README.md#local-research-demo) |
| 10 · Delivery | This report records verified evidence and unfinished requirements. The [walkthrough slides](BrainScan_Research_Walkthrough.pptx) and [demo video](BrainScan_Demo.mp4) are ready for team review. Final submission and team walkthroughs remain open. |

## Limitations and conclusion

The experiments use 2D public-research slices with no external clinical validation. Kaggle patient separation cannot be checked without patient identifiers. The datasets overlap, and label quality was not independently verified by clinicians. Grad-CAM is a post hoc attribution. The optional image screen has preliminary evidence from a small set of proxy controls. The duplicate audit establishes considerable leakage risk in the original Kaggle split. Across the completed E05 comparisons, image-level evaluation gave higher mean macro-F1. The size of the gap varied across models and datasets.

AI assisted with implementation, testing, and report drafting. The team should review the underlying evidence and follow its institution's disclosure requirements. [AI assistance log](../docs/ai_log.md)

## Reproduction and provenance

Use the [repository commands](../README.md), [frozen split hashes](../data/manifests/splits_hashes.json), [model configs](../configs/), and [source result tables](../results/tables/). The [results notebook](../notebooks/03_results.ipynb) reads the saved tables. The [failure analysis notebook](../notebooks/04_error_analysis.ipynb) displays the case-level evidence. Checkpoint files and raw dataset images are kept outside Git.
