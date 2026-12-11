# BrainScan AI project plan

> Research prototype. It is not for clinical use.

This working plan updates the delivery status and scope from the [original project guide v2.0](../BrainScan_AI_Project_Document_v2.pdf), especially Sections 9, 15, 17 and 20.

## Objectives and ownership

- **Research.** Measure how image-level splitting changes apparent MRI classification performance relative to patient-grouped Figshare and duplicate-grouped Kaggle evaluation. Report the changes in accuracy, macro-F1 and per-class F1 alongside the dataset audit.
- **Detection.** Evaluate whether the research demo can flag tumour versus no tumour on a held-out MRI slice, including missed tumours, false alarms and abstentions. Kaggle provides both labels. Figshare supports classification among the three tumour types and mask-based explainability. A stronger detection claim requires an independent cohort with both labels and verified patient separation.
- **Team.** Tejas is the project leader and owns frontend, integration, E06, E09 and the final report. Janci owns the data audit, frozen splits, preprocessing and Custom CNN, and shares E05 with Tejas. Anil owns transfer learning, model evaluation, explainability, robustness and failure analysis.

## Acceptance status

| Guide phase | Status and evidence |
| --- | --- |
| 0–4 · Setup, data, audit, frozen splits and pipeline | Implemented. The repository has dataset cards, EDA notebooks, hash and overlap audits, frozen manifests and training-only preprocessing. [Reproduction commands](../README.md) · [Frozen split hashes](../data/manifests/splits_hashes.json) · [E01 audit](../experiments/leakage/leakage_report.md) |
| 5–6 · CNN and transfer models | The published grouped comparison covers the three models across the planned folds and seeds. Reproducing every sample-level result requires the original run bundles, which are not all available in this checkout. [Run coverage](../results/tables/transfer_coverage.csv) · [Scores and intervals](../results/tables/transfer_per_run.csv) · [E03 paired comparison](../results/tables/e03_resnet18_paired.csv) · [E04 cost](../results/tables/e04_performance_and_cost.csv) |
| 7 · E05 leakage effect | **In progress.** The CNN batch is running on the frozen splits. The paired Figshare pilot is preliminary. The guide calls for the best model on both Figshare split types. The current batch uses the Custom CNN on both datasets. To close the original requirement, run the matched Figshare control for the leading pretrained backbone under a fixed selection rule, or explicitly document the departure in the final report. [Pilot evidence](../results/tables/e05_split_pilot.csv) · [CNN runner](../experiments/leakage/run_e05_cnn.py) |
| 7 · E06, E08 and E09 | Metadata-only and fixed-checkpoint image masking checks are available for E06. E08 perturbation tables and severity curves are published. E09 validation-derived calibration and risk–coverage results cover the installed Figshare models and Kaggle CNN checkpoint. Wider replication across seeds and data sources remains a follow-up. [E06 baseline](../results/tables/e06_metadata_baseline.csv) · [E06 image check](../results/tables/e06_kaggle_image_check_cnn_s42_f0.json) · [E08 robustness curves](../results/figures/e08_robustness_across_runs.png) · [E09 and follow-up evidence](../reports/review_followup.md) |
| 8 · Explainability and failures | Grad-CAM, occlusion and Figshare mask-overlap comparisons are implemented. The local CNN has published case overlays and a label/duplicate error audit. Broader case-level review depends on recovering the original study artifacts. [Held-out coverage](../results/tables/heldout_analysis_coverage.csv) · [Case audit](../results/explainability/figshare_cnn_demo/error_audit.csv) |
| 9 · App | FastAPI and React with MRI Analysis, Model Lab and Dataset Lab are implemented. Live model options depend on the installed checkpoints. [Local setup](../README.md#local-research-demo) · [Model card](../MODEL_CARD.md) |
| 10 · Delivery | Research report, notebooks, slides, demo video and AI log are present. The E06 metadata command reproduced the archived table values in a clean export of the repository. Refresh the E05 figures and report after the runs finish. Team walkthroughs and submission remain open. [Report](../reports/brainscan_research_report.md) · [AI log](ai_log.md) |

## Features delivered beyond the original demo

- Animated landing page with a robot guide, hand-drawn anatomy and an interactive 3D brain explorer. The upload workspace has its own route.
- Side-by-side inference with Grad-CAM and an equal-weight three-model average when all three checkpoints are available and none abstains.
- Batch inference with CSV export and downloadable HTML research reports. Browser uploads have metadata removed before sending, and the demo does not retain uploaded files.
- Optional validation-derived image screening and per-checkpoint calibration. The control set gives initial evidence about screening performance.
- De-overlapped cross-dataset evaluation, training ablations and compute receipts, Grad-CAM weight randomization, patient-level aggregation, a pilot ensemble evaluation and an ONNX parity benchmark. [Review follow-up](../reports/review_followup.md) · [Model card](../MODEL_CARD.md)

The guide lists U-Net and EfficientNet-B0 as optional, autoencoder OOD as deferred, and generative augmentation as future work.

## Remaining acceptance work

1. Allow the active E05 CNN batch to finish. Verify every run receipt and publish the accuracy, macro-F1 and class-level deltas with the run counts. Address the Figshare best-model protocol above before calling the comparison final.
2. Keep the Kaggle tumour-presence check as an internal, slice-level estimate. Report full-coverage and screened metrics together, including missed tumours and how many positive slices the system abstained on. Independently verify tumour-presence performance on data with both labels, patient IDs and suitable overlap checks. Kaggle duplicate groups alone cannot establish patient independence.
3. Collect the original per-image predictions, checkpoints, training logs and case overlays so the rest of the benchmark can be reproduced. Update the final report and slides with the verified figures and record the team walkthroughs.
