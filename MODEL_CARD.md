# BrainScan AI model card

**Research prototype. Not for clinical use.**

## Intended use

BrainScan AI demonstrates single-slice brain MRI classification, dataset leakage audits and model explainability. Use de-identified PNG or JPEG images for research and education. This prototype is unsuitable for patient care, screening, diagnosis, treatment decisions and ruling out a tumour. The Figshare classifiers choose among glioma, meningioma and pituitary tumour. The Kaggle classifiers also include a no-tumour class.

The project compares a Custom CNN, ResNet18 and MobileNetV2. The workspace compares locally installed checkpoints and offers an equal-weight average if all three models are available and none abstains. Published results and locally trained checkpoint results can differ. Consult the run IDs and checksums in the evidence tables.

## Evidence

- Internal evaluations use reviewed Figshare patient groups and Kaggle duplicate groups. The model table reports individual runs with their held-out accuracy and macro-F1. [Grouped metrics](results/tables/transfer_per_run.csv)
- On the grouped Kaggle holdout, the local CNN missed 30 of 772 tumour-positive slices and falsely flagged 19 of 257 negative slices at full coverage. With image screening and the confidence threshold, it missed 16 accepted positive slices, falsely flagged 14 accepted negative slices, and abstained on 141 slices. These are slice-level results from one checkpoint and one split. [Tumour-presence results](results/tables/e06_kaggle_image_check_cnn_s42_f0.json)
- The equal-weight ensemble of the three local pilot runs scored **92.17% accuracy** and **90.68% macro-F1** on 613 matched held-out Figshare slices. This measures their raw probability average on a single fold and seed. [Pilot ensemble](results/tables/pilot_ensemble_per_run.csv)
- On Figshare fold 0, seed 42, patient aggregation averaged the class probabilities across each patient's slices. The local Custom CNN scored **81.31% slice macro-F1** and **85.68% patient macro-F1** across 613 held-out slices and 41 reviewed patient groups. [Patient pilot](results/tables/pilot_patient_per_run.csv)
- The Figshare CNN achieved **71.10% accuracy** and **70.88% macro-F1** on 3,554 de-overlapped Kaggle images from the three shared classes. The strict reverse audit, using the Kaggle training and validation images, retained 64 Figshare slices and no pituitary examples. The Kaggle CNN scored **42.19% accuracy** on those remaining slices. That cohort cannot support a three-class macro-F1 comparison. A sensitivity run that removed only matched slices reached **62.84% macro-F1** on 1,473 slices. That cohort can include patients linked to the source through other slices. [Forward study](results/tables/cross_figshare_cnn_s42_f0.json) · [Strict reverse study](results/tables/cross_kaggle_cnn_s42_f0.json) · [Slice-only sensitivity analysis](results/tables/cross_kaggle_cnn_s42_f0_slice_filtered.json)
- The Figshare CNN Grad-CAM check used the same target class before and after weight resets. Median rank correlation with trained maps was **0.361** after resetting the head. It was **0.042** after a full reset among 28 of 36 held-out images with defined correlations. Eight fully reset maps were flat. ResNet18’s median full-reset correlation was **-0.228** and MobileNetV2’s was **0.086** with the same sampling protocol. [Custom CNN](results/tables/gradcam_randomization_figshare_cnn_s42_f0.json) · [ResNet18](results/tables/gradcam_randomization_figshare_resnet18_s42_f0.json) · [MobileNetV2](results/tables/gradcam_randomization_figshare_mobilenetv2_s42_f0.json)
- The Figshare image screen rejected **19/20** bundled non-MRI controls and **40/613** held-out MRI slices. The controls are a small proxy set. Confidence calibration and its threshold use validation MRI slices. The Kaggle CNN’s screen and confidence cutoff together retained **86.30%** of 1,029 held-out slices at **91.10%** accuracy among accepted predictions. [Figshare screening](results/tables/image_screen_figshare.json) · [Figshare calibration](results/tables/e09_figshare_cnn_patient_reviewed_s42_f0.json) · [Kaggle calibration](results/tables/e09_kaggle_cnn_grouped_s42_f0.json)

- ONNX export reproduced the Figshare CNN’s class choices on 16 held-out slices, with a maximum absolute logit difference of about 0.0000024 in the parity batch. The CPU receipt records warmed batch-one median and p95 latency for both runtimes on the shared development machine. [CPU benchmark](results/tables/onnx_figshare_cnn_s42_f0.json)

## Failure modes and output interpretation

- Changes in scanner, protocol, orientation, image quality and patient population can reduce accuracy. The Figshare files do not supply reliable per-slice orientation labels, so axial, coronal and sagittal performance remains unknown.
- Hash matching can miss scans altered by cropping, compression or different processing. Cross-source overlap and dataset-specific artefacts can bias performance.
- Image screening evaluates resemblance to a reference set. A high class score can occur on photographs, CT and unfamiliar MRI. A low calibrated score triggers abstention, and an upload may still pass when calibration or screening is unavailable.
- Grad-CAM shows which regions influenced a class score. It can highlight backgrounds and artefacts. The weight-reset check measures dependence on learned weights. Tumour localization needs separate validation.
- The downloadable HTML report embeds the available overlays and scores locally. It contains scan pixels in the overlay and should be handled as sensitive research material.
