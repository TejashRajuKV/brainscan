# Final Project vs BrainScan and four published MRI studies

15 December 2026 · Research and coursework only · Four-class classification of individual MRI slices

**Choose Final Project for the seven-model demonstration. Choose BrainScan as the stronger example of validation work.** BrainScan’s highest reported Kaggle accuracy is 98.06% against our 97.06%. The test sets differ too much to declare an accuracy winner. Neither result establishes how well the system works on new patients.

**Our strongest selling point** is that a user can upload one image locally, compare seven trained classifiers, inspect which regions influenced each result, and see when the system declines to answer. We can quantify how many mistakes that avoids and how many correct answers it costs. The combination is more defensible than claiming a new architecture or the highest accuracy.

> This comparison describes the original seed-42 release. The [follow-up study](study/README.md) adds three-seed results, two external cohorts, robustness tests and an optional normalization mode. The original split remains fixed.

## 1. Which model should we use?

Keep **MobileNetV2** as the default. It has the highest full-test accuracy with 2.23 million parameters. Use **Compare all seven** to inspect disagreement. If we want a simpler alternative to the ensemble, test ConvNeXt V2-Tiny first. It made two accepted errors at almost identical coverage.

[Original benchmark](https://github.com/Janci-Kundana/brainscan/blob/fc053ed/results/tables/kaggle_models_summary.csv) and [screening audit](https://github.com/Janci-Kundana/brainscan/tree/fc053ed/reports/prediction_audit) · Same 408 images, seed 42, one run each. Macro F1 gives each class equal weight. Coverage is the fraction receiving an answer.

| Model | Parameters | Full accuracy | Macro F1 | Coverage | Correct / answered |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 2.23M | **97.06%** | **97.03%** | 92.89% | 374/379 |
| ConvNeXt V2-Tiny | 27.87M | 96.08% | 96.25% | 90.20% | 366/368 |
| MobileNetV4 Conv-Medium | 8.44M | 96.08% | 95.88% | 90.44% | 363/369 |
| ResNet18 | 11.18M | 95.59% | 95.60% | 91.42% | 370/373 |
| DINOv3 ConvNeXt-Tiny | 27.82M | 94.85% | 94.63% | 87.25% | 351/356 |
| MedViT V2-Tiny | 38.67M | 93.63% | 92.80% | 87.01% | 347/355 |
| Custom CNN | 1.17M | 83.82% | 84.42% | 82.60% | 301/337 |
| Seven-model average | All seven | 96.57% | — | 90.44% | **367/369** |

**What 99.46% means.** The original average got 394/408 right. The updated ensemble answered 369 cases correctly 367 times, made two errors and withheld 39 answers. Those 39 included 12 prior mistakes and 27 prior correct predictions. Always show 99.46% alongside 90.44% coverage. The raw ensemble got two fewer images right than MobileNetV2.

**What the extra six models buy us.** I matched [screened responses](https://github.com/Janci-Kundana/brainscan/blob/fc053ed/reports/prediction_audit/screened_predictions.csv) by image. Of MobileNetV2’s five accepted mistakes, the ensemble withheld three and repeated two. It also withheld 15 correct MobileNetV2 answers and recovered eight correct answers where MobileNetV2 abstained. That leaves seven fewer correct answers and three fewer errors overall. On Te-me_169.jpg all seven predicted pituitary against a meningioma reference. The ensemble score was 99.98%. Review the image and annotation before assigning a cause.

## 2. How the two projects compare

Both start from the same 7,200 image IDs, hashes and labels. Our benchmark uses one representative per orientation-aware group. BrainScan retains all images and groups related files together. The comparison below uses its linked Kaggle runs, separate from its three-class Figshare experiments.

| Measure | [Final Project](https://github.com/Janci-Kundana/brainscan/tree/fc053ed) | [BrainScan](https://github.com/TejashRajuKV/brainscan/tree/2a27da8) |
|---|---|---|
| Train / validation / test | 2,035 / 407 / 408 | 5,143 / 1,028 / 1,029 |
| Custom CNN accuracy | 83.82% | 92.32% |
| ResNet18 accuracy | 95.59% | **98.06%** |
| MobileNetV2 accuracy | **97.06%** | 97.96% |
| Best run macro F1 | 97.03% | 98.05% |
| Screened MobileNetV2 | 98.68% on 379/408 answered | 99.88% on 840/1,029 answered |
| Application | Local web UI, automatic weight downloads, seven-model comparison, calibrated average with a five-vote minimum | Local upload UI, three architectures, explanations and abstention. Its average requires all three to answer |
| Research advantage | Broader architecture comparison including pretrained DINOv3 and a locally implemented MedViT trained from scratch | Patient aggregation, cross-dataset testing, robustness experiments and heatmap checks, many on Figshare |

The comparison used the separate BrainScan checkout’s per-run results, checkpoint verification and model card. Local verification may differ from its public files. Both projects provide explanations and reject some uncertain inputs. Neither feature alone distinguishes ours.

### Why the lead is inconclusive

I reran the [local comparison script](compare_benchmarks.py) against both projects’ stored predictions and [independent grouping annotations](https://github.com/linhduongtuan/brain-tumor-qml/tree/9add2665ec28e297faca67fd3ade0465b2f503b9/results/revision). Only **56 images** were in both test sets. On those, ResNet18 tied at 54/56. MobileNetV2 scored 53/56 here and 55/56 in BrainScan. The training sets still differed.

| Potential link from test images to training | Final Project | BrainScan |
|---|---:|---:|
| Same independently identified duplicate group | 65 | 637 |
| Additional links through recovered patient IDs | 264 | 292 |
| Additional indirect links through combined groups | 9 | 1 |
| **Total flagged** | **338/408 (82.8%)** | **930/1,029 (90.4%)** |

These are potential links, not counts of confirmed duplicates or estimates of score inflation. Only 11 common test images had no detected training link in either project. Removing flagged rows would leave just three pituitary examples here and zero there. Rebuild the split before training. Preserve these scores as the original benchmark.

## 3. How published projects compare

All four studies address the same four labels. Scores are author-reported on different partitions. Use them to choose experiments, not to rank systems.

| Published work | Reported accuracy | Takeaway for our project |
|---|---|---|
| [Disci et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11719945/) | Xception **95.27%**, 1,311 test images after 5,712 training images | Six pretrained CNNs provide context for our compact baseline. Glioma recall was 88.67%, showing why a class breakdown matters. |
| [WICA-Net-M, Tables 5–6](https://www.mdpi.com/2073-431X/15/9/586) | **99.42%** on Nickparvar V1 and **95.25%** on V2, three-seed means | The same architecture’s score changed by 4.17 points across versions. Data composition and overlap both matter. |
| [CNN–Transformer, §§3–4](https://link.springer.com/article/10.1007/s44584-026-00012-x) | **97.40%** across five image-level folds on 7,200 images, versus 96.71% for CNN alone | A matched comparison isolates the added component better than comparing unrelated networks. Patient separation was unverified. |
| [Leakage-aware benchmark, Protocol 3, Table 4](https://www.mdpi.com/2075-4418/16/21/3485) | EfficientNet-B0 with linear head **94.5%** using duplicate and available patient groups | Across fine-tuned models, accuracy on 76 glioma images from a different source was only 46.1–61.8%. Evaluate unseen sources separately. |

**External testing needs an overlap check.** The [WICA-Net-M audit, §5.2.2](https://www.mdpi.com/2073-431X/15/9/586) matched 857 of 1,000 BRISC test images byte-for-byte to the full Nickparvar collection. That does not tell us how many match our specific training set. Check each candidate dataset against our actual files before calling it independent.

## 4. What to improve, in order

1. **Build a fair second benchmark first.** Combine orientation-aware groups, independent duplicate links and available patient IDs before splitting. Review conflicting labels and large groups. Keep unknown IDs explicit. Publish split hashes and demonstrate zero detected group crossings. Give both projects the same partitions without merging their code.
2. **Test whether foundation-model pretraining helps.** Repeat MobileNetV2, ResNet18 and DINOv3 at seeds 42, 123 and 2026. Add supervised ConvNeXt-Tiny with the same backbone as DINOv3. Compare frozen and fine-tuned features under the same budget. Report mean macro F1, spread, per-class recall and group-level confidence intervals. DINOv3 currently trails MobileNetV2 by nine images. The experiment cannot yet isolate the effect of pretraining.
3. **Target the recurring errors.** Eight of MobileNetV2’s 12 errors were meningioma–pituitary swaps. Review labels independently and use validation examples for changes. A random forest using file dimensions, size, borders and intensity reached 73.53% versus a 40.44% majority baseline. Compare borders alone, brain crops and full images to test for shortcuts. This baseline does not establish which cues the networks use.
4. **Prove that rejection helps fairly.** Reserve independent calibration data. Compare single models and the ensemble at matched coverage around 90%. Track wrong answers, abstentions and coverage by class. The ensemble answered 87/105 meningioma images but 46/46 no-tumor images. Calibration error improved for the ensemble yet worsened for five individual models. Three grayscale controls passed the screen. Test a fresh set of non-MRI and unsupported scans.
5. **Make the demo easier to trust and run.** Show coverage beside accuracy, an explicit rejection reason, and a warning when models disagree. Display model download progress and check dependencies before setup. Test a clean installation on Intel Mac, Apple Silicon and Windows. Measure CPU time and peak memory on the same device before choosing whether to run all seven automatically.
6. **Validate outside this collection.** Freeze the decision rules, then evaluate an independent, patient-identified cohort containing all four classes. Report results by source and patient. Where masks exist, compare lesion occlusion with a matched control area and check whether heatmaps change after weight randomization.

**Best next deliverable** — A shared, group-separated benchmark with MobileNetV2, ResNet18 and DINOv3, plus a chart showing errors versus coverage. This would improve the evidence for the project more than adding an eighth classifier.

*Scope. This review recomputed comparisons from saved predictions and manifests. It did not retrain models or independently reproduce the published studies. The application is an educational research prototype and has no demonstrated clinical validity.*
