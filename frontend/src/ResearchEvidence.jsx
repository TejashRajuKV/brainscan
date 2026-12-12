import React from 'react';
import { percent, useResearch } from './researchApi.js';

const names = {
  figshare: 'Figshare', kaggle: 'Kaggle', cnn: 'Custom CNN', custom_cnn: 'Custom CNN',
  resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2', notumor: 'No tumour', center: 'Centre',
  gradcam: 'Grad-CAM', random: 'Random', all_metadata: 'All metadata',
  dimensions_and_file_size: 'Dimensions and file size', intensity_and_border: 'Intensity and border',
  clean: 'Full image', border_only: 'Border only', centre_only: 'Centre only',
  resnet18_pretrained: 'ResNet18 · ImageNet V1', resnet18_random_init: 'ResNet18 · random initialization',
  resnet18_margin_crop: 'ResNet18 · margin crop', resnet18_max_scale: 'ResNet18 · maximum scaling',
  mobilenetv2_pretrained: 'MobileNetV2 · ImageNet V2', cnn_matched_budget: 'Custom CNN · matched budget',
};
const name = (key) => names[key] ?? key;
const number = (value) => value == null || value === '' ? '—' : Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 });
const fraction = (value) => value == null ? '—' : Number(value).toFixed(3);
const points = (value) => value == null ? '—' : `${100 * value >= 0 ? '+' : ''}${(value * 100).toFixed(2)} pp`;
const interval = (low, high, format = percent) => low == null || high == null ? '—' : `${format(low)} to ${format(high)}`;

function EvidenceTable({ title, columns, rows }) {
  if (!rows.length) return null;
  return (
    <div className="research-table">
      <table>
        <caption>{title}</caption>
        <thead><tr>{columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr></thead>
        <tbody>{rows.map(([key, label, ...cells]) => (
          <tr key={key}>
            <th scope="row">{label}</th>
            {cells.map((cell, index) => <td key={columns[index + 1]}>{cell}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function InputEvidence({ evidence, dataset }) {
  const shortcut = dataset === 'kaggle' ? evidence.shortcut : null;
  const detection = shortcut?.tumour_presence;
  return (
    <details className="evidence-panel">
      <summary>Input screening, calibration and shortcuts</summary>
      <p>These were held-out research checks. The image screen was tested with a small set of proxy non-MRI images.</p>
      <EvidenceTable title="Image-screen evaluation" columns={['Dataset', 'MRI slices rejected', 'Non-MRI controls rejected', 'AUROC']}
        rows={evidence.screening.filter((r) => r.dataset === dataset).map((r) => [
          r.dataset, name(r.dataset), `${r.test_mri_rejected} / ${number(r.n_test_mri)}`,
          `${r.non_mri_rejected} / ${r.n_non_mri_controls}`, fraction(r.control_auroc),
        ])} />
      <EvidenceTable title="Calibration and selective prediction" columns={['Model and seed', 'ECE before', 'ECE after', 'Confidence-only coverage', 'Accepted accuracy', 'Coverage with screen', 'Accepted accuracy with screen']}
        rows={evidence.calibration.filter((r) => r.dataset === dataset).map((r) => [
          r.run_id, `${name(r.model)} · seed ${r.seed}`, percent(r.ece_before), percent(r.ece_after),
          percent(r.test_coverage), percent(r.test_accepted_accuracy),
          percent(r.image_screen?.test_coverage), percent(r.image_screen?.test_accepted_accuracy),
        ])} />
      {dataset === 'kaggle' && <>
        <EvidenceTable title="E06 · Kaggle metadata baseline" columns={['Input', 'Balanced accuracy', 'Macro-F1', 'Macro AUROC']}
          rows={evidence.metadata.map((r) => [r.feature_set, name(r.feature_set), percent(r.balanced_accuracy), percent(r.macro_f1), fraction(r.macro_roc_auc_ovr)])} />
        <EvidenceTable title="E06 · Kaggle Custom CNN masking check" columns={['Input', 'Balanced accuracy', 'Macro-F1', 'Macro AUROC']}
          rows={Object.entries(shortcut?.four_class_inputs ?? {}).map(([input, r]) => [
            input, name(input), percent(r.balanced_accuracy), percent(r.macro_f1), fraction(r.macro_roc_auc_ovr),
          ])} />
        {detection && <>
          <EvidenceTable title="Tumour presence · Kaggle Custom CNN held-out slices" columns={['Protocol', 'Coverage', 'Sensitivity among accepted slices', 'Specificity among accepted slices', 'Missed tumours', 'False alarms', 'Abstained positive slices', 'Abstained negative slices']}
            rows={Object.entries({ 'All slices': detection.all_slices, 'Screen and confidence threshold': detection.screen_and_confidence }).map(([label, r]) => [
              label, label, percent(r.coverage), percent(r.sensitivity_accepted), percent(r.specificity_accepted),
              number(r.false_negatives), number(r.false_positives), number(r.abstained_tumour), number(r.abstained_no_tumour),
            ])} />
          <p>The binary evaluation used {number(shortcut.n_test)} held-out slices. Kaggle has no patient IDs to verify patient independence.</p>
        </>}
      </>}
    </details>
  );
}

function ModelEvidence({ evidence, dataset }) {
  return (
    <details className="evidence-panel">
      <summary>Per-class scores, transfer and compute</summary>
      <EvidenceTable title="Grouped benchmark class averages" columns={['Model and class', 'Runs', 'Precision', 'Recall', 'F1']}
        rows={evidence.class_metrics.filter((r) => r.dataset === dataset).map((r) => [
          `${r.model}/${r.class}`, `${name(r.model)} · ${name(r.class)}`, r.runs, percent(r.precision), percent(r.recall), percent(r.f1),
        ])} />
      <EvidenceTable title="E03 · ResNet18 minus Custom CNN" columns={['Fold and seed', 'Accuracy change', 'Macro-F1 change', 'Grouped bootstrap interval for macro-F1 change']}
        rows={evidence.paired.filter((r) => r.dataset === dataset).map((r) => [
          `${r.fold}/${r.seed}`, `Fold ${r.fold} · seed ${r.seed}`, points(r.accuracy_delta), points(r.macro_f1_delta),
          interval(r.delta_macro_f1_ci_low, r.delta_macro_f1_ci_high, points),
        ])} />
      <EvidenceTable title="E04 · Model size and batch-one inference by device" columns={['Model and device', 'Runs', 'Parameters', 'Checkpoint size (MB)', 'Mean latency (ms)']}
        rows={evidence.model_cost.filter((r) => r.dataset === dataset).map((r) => [
          `${r.model}/${r.device}`, `${name(r.model)} · ${r.device.toUpperCase()}`, r.accuracy_count,
          number(r.total_params_mean), number(r.checkpoint_size_mb_mean), number(r.inference_ms_batch1_mean),
        ])} />
      <EvidenceTable title="Cross-dataset test · three shared tumour classes" columns={['Training → test', 'Excluded slices', 'Test slices', 'Accuracy', 'Macro-F1', 'Macro-F1 95% interval']}
        rows={evidence.cross_dataset.filter((r) => r.training_dataset === dataset).map((r) => [
          `${r.model}/${Boolean(r.slice_filtered)}`, `${name(r.model)} · ${name(r.training_dataset)} → ${name(r.evaluation_dataset)}${r.slice_filtered ? ' (slice filter)' : ''}`,
          number(r.excluded_shared), number(r.n_test), percent(r.accuracy), percent(r.macro_f1), interval(r.macro_f1_ci_low, r.macro_f1_ci_high),
        ])} />
      <p>The cross-dataset checks used one checkpoint per row and excluded detectable overlap. Slice filtering can leave other slices from linked patients.</p>
      <EvidenceTable title="Available training receipts" columns={['Run', 'Receipt', 'Published benchmark match', 'Hardware or device', 'Completed epochs', 'Best epoch', 'Training and validation (s)']}
        rows={evidence.training_compute.filter((r) => r.dataset === dataset).map((r) => [
          r.receipt_sha256, r.run_id, r.receipt_sha256.slice(0, 8),
          ({ True: 'Yes', False: 'No' })[r.matches_published_benchmark_scores] ?? '—',
          r.hardware || r.device || '—', number(r.epochs_completed), number(r.best_epoch), number(r.train_validation_seconds),
        ])} />
    </details>
  );
}

function FigshareEvidence({ evidence }) {
  const onnx = evidence.onnx;
  return (
    <details className="evidence-panel">
      <summary>Explainability, ablations and ONNX</summary>
      <EvidenceTable title="E07 · Attribution overlap with Figshare masks" columns={['Model and method', 'Runs', 'Energy inside mask', 'Intersection over union', 'Peak inside mask']}
        rows={evidence.mask_overlap.map((r) => [
          `${r.model}/${r.method}`, `${name(r.model)} · ${name(r.method)}`, r.energy_inside_count,
          percent(r.energy_inside_mean), percent(r.iou_mean), percent(r.pointing_hit_mean),
        ])} />
      <EvidenceTable title="Grad-CAM weight randomization" columns={['Model and reset', 'Slices with defined correlation', 'Median rank correlation', 'Flat heatmaps']}
        rows={evidence.gradcam_randomization.flatMap((r) => Object.entries(r.stages).map(([stage, m]) => [
          `${r.model}/${stage}`, `${name(r.model)} · ${stage === 'head' ? 'head' : 'all weights'}`,
          `${m.n_defined} / ${m.n}`, fraction(m.median_spearman), m.randomized_flat,
        ]))} />
      <EvidenceTable title="Matched Figshare training pilot · fold 0, seed 42" columns={['Variant', 'Test macro-F1', 'Epochs', 'Best epoch', 'Training and validation (s)']}
        rows={evidence.ablations.map((r) => [
          r.variant, name(r.variant), percent(r.macro_f1), r.epochs_completed, r.best_epoch, number(r.train_validation_seconds),
        ])} />
      <EvidenceTable title="Paired macro-F1 changes versus pretrained ResNet18" columns={['Variant', 'Change', '95% interval']}
        rows={evidence.ablation_pairs.map((r) => [
          r.variant, name(r.variant), points(r.delta_macro_f1),
          interval(r.delta_macro_f1_ci_low, r.delta_macro_f1_ci_high, points),
        ])} />
      {onnx && <EvidenceTable title="ONNX parity · local Custom CNN, one CPU thread"
        columns={['Model', 'PyTorch median (ms)', 'ONNX median (ms)', 'Parity slices', 'Maximum absolute logit difference']}
        rows={[[onnx.onnx_sha256, name(onnx.model), number(onnx.pytorch_cpu.median_ms), number(onnx.onnxruntime_cpu.median_ms),
          onnx.parity_slices, onnx.max_absolute_logit_difference.toExponential(2)]]} />}
    </details>
  );
}

function PilotEvidence({ evidence, dataset }) {
  const pilots = Object.fromEntries(evidence.pilots.map(({ experiment, metrics, split_counts }) => [experiment, { ...metrics, split_counts }]));
  const segmentation = pilots.e10;
  const screening = pilots.e11;
  const transformer = pilots.vit;
  const augmentation = ['e12-vae', 'e12-diffusion'].flatMap((id) => {
    const row = pilots[id];
    return row ? [[id, id === 'e12-vae' ? 'VAE' : 'Diffusion', percent(row.real_resample_control.macro_f1), percent(row.synthetic_augmentation.macro_f1),
      points(row.synthetic_augmentation.macro_f1 - row.real_resample_control.macro_f1)]] : [];
  });
  return (
    <details className="evidence-panel">
      <summary>EfficientNet-B0 and future-work pilots</summary>
      <EvidenceTable title="EfficientNet-B0 grouped benchmark" columns={['Dataset', 'Runs', 'Accuracy', 'Macro-F1']}
        rows={evidence.efficientnet.filter((r) => r.dataset === dataset).map((r) => [r.dataset, name(r.dataset), r.runs, percent(r.accuracy_mean), percent(r.macro_f1_mean)])} />
      {dataset === 'figshare' && <>
        <p>The exploratory pilots used Figshare fold 0, seed 42.</p>
        <ul className="pilot-metrics">
          {segmentation && <li><strong>U-Net segmentation</strong> · Dice {fraction(segmentation.mean_slice_dice)}, IoU {fraction(segmentation.mean_slice_iou)}</li>}
          {screening && <li><strong>Autoencoder screening</strong> · AUROC {fraction(screening.ood_auroc)}, {screening.mri_rejected}/{screening.split_counts.test} MRI slices rejected, {screening.non_mri_rejected}/{screening.n_non_mri_controls} proxy controls rejected</li>}
          {transformer && <li><strong>Vision Transformer</strong> · {percent(transformer.accuracy)} accuracy, {percent(transformer.macro_f1)} macro-F1</li>}
        </ul>
        <EvidenceTable title="Synthetic augmentation · real held-out slices" columns={['Generator', 'Real-only control macro-F1', 'Augmented macro-F1', 'Change']} rows={augmentation} />
      </>}
    </details>
  );
}

export default function ResearchEvidence({ dataset }) {
  const { data: evidence, error, reload, loading } = useResearch('/results/evidence');
  return (
    <section className="research-evidence" aria-labelledby="study-evidence-title">
      <h3 id="study-evidence-title">Study evidence</h3>
      {error && <p role="status">{error} <button className="text-button" type="button" onClick={reload}>Retry</button></p>}
      {loading && !evidence && <p role="status">Loading study evidence…</p>}
      {evidence && <>
        <InputEvidence evidence={evidence} dataset={dataset} />
        <ModelEvidence evidence={evidence} dataset={dataset} />
        {dataset === 'figshare' && <FigshareEvidence evidence={evidence} />}
        <PilotEvidence evidence={evidence} dataset={dataset} />
      </>}
    </section>
  );
}
