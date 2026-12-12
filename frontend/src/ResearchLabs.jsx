import React, { useState } from 'react';
import { apiPath, percent, useResearch } from './researchApi.js';
import ResearchEvidence from './ResearchEvidence.jsx';
import './researchLabs.css';

const displayModel = { cnn: 'Custom CNN', custom_cnn: 'Custom CNN', resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2', ensemble: 'Three-model average' };
const meanWithSpread = (value, sd) => sd == null ? percent(value) : `${percent(value)} ± ${percent(sd)}`;
const count = (value) => value == null ? '—' : value.toLocaleString();
const points = (value) => value == null ? '—' : `${value > 0 ? '+' : ''}${(value * 100).toFixed(2)} pp`;
const e05Score = (value) => value == null ? '—' : `${(value * 100).toFixed(2)}%`;

function LeakageComparison({ row, dataset }) {
  if (!row) return null;
  const metrics = [
    ['Accuracy', row.clean_acc_mean, row.leaky_acc_mean, row.delta_acc],
    ['Macro-F1', row.clean_macro_f1_mean, row.leaky_macro_f1_mean, row.delta_macro_f1],
  ];
  return (
    <section aria-labelledby="e05-title">
      <h3 id="e05-title">E05 · Custom CNN split comparison</h3>
      <p>Image-level splitting can put related scans in different partitions. The two split methods can also hold out different images. Changes shown are image-level minus grouped.</p>
      <div className="research-table"><table>
        <thead><tr><th scope="col">Metric</th><th scope="col">{dataset === 'figshare' ? 'Patient-grouped' : 'Duplicate-grouped'}</th><th scope="col">Image-level</th><th scope="col">Change</th></tr></thead>
        <tbody>{metrics.map(([label, grouped, image, delta]) => <tr key={label}>
          <th scope="row">{label}</th><td>{e05Score(grouped)}</td><td>{e05Score(image)}</td><td>{points(delta)}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="research-table"><table>
        <thead><tr><th scope="col">Class</th><th scope="col">F1 change</th></tr></thead>
        <tbody>{[['Glioma', row.delta_f1_glioma], ['Meningioma', row.delta_f1_meningioma], ['Pituitary', row.delta_f1_pituitary], ['No tumour', row.delta_f1_notumor]]
          .filter(([, delta]) => delta != null).map(([label, delta]) => <tr key={label}>
            <th scope="row">{label}</th><td>{points(delta)}</td>
          </tr>)}</tbody>
      </table></div>
    </section>
  );
}

function TrainingCurves({ curves }) {
  const [selected, setSelected] = useState(0);
  const history = curves[selected]?.history;
  if (!history) return <p>Training curves appear when run histories are installed.</p>;
  const points = (metric) => history.map((epoch, index) => {
    const x = 30 + index * 560 / Math.max(1, history.length - 1);
    return `${x},${140 - epoch[metric] * 120}`;
  }).join(' ');

  return (
    <section className="research-curves" aria-label="Training curves">
      <div className="field">
        <label htmlFor="curve-run">Training run</label>
        <select id="curve-run" value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
          {curves.map(({ run_id: id, label, source }, index) => <option key={`${source ?? 'local'}/${id}/${index}`} value={index}>{label || id}</option>)}
        </select>
      </div>
      <svg viewBox="0 0 620 165" role="img" aria-label="Training and validation macro-F1 by epoch, from 0 to 100 percent">
        <path d="M30 20V140H590" fill="none" stroke="currentColor" strokeOpacity=".35" />
        <polyline points={points('train_macro_f1')} fill="none" stroke="var(--workspace-train)" strokeWidth="2.5" />
        <polyline points={points('val_macro_f1')} fill="none" stroke="var(--workspace-validation)" strokeWidth="2.5" />
        <text x="7" y="25" fill="currentColor" fontSize="12">1.0</text>
        <text x="7" y="143" fill="currentColor" fontSize="12">0.0</text>
        <text x="30" y="158" fill="currentColor" fontSize="12">1</text>
        <text x="570" y="158" fill="currentColor" fontSize="12">{history.at(-1).epoch}</text>
      </svg>
      <p><span>Training macro-F1</span> <span>Validation macro-F1</span></p>
    </section>
  );
}

function ResNetSplitComparison({ metrics }) {
  const labels = { accuracy: 'Accuracy', macro_f1: 'Macro-F1', f1_glioma: 'Glioma F1', f1_meningioma: 'Meningioma F1', f1_pituitary: 'Pituitary F1' };
  return (
    <section aria-labelledby="resnet-split-title">
      <h3 id="resnet-split-title">E05 · ResNet18 split comparison</h3>
      <p>{metrics[0].pairs} matched fold and seed pairs on Figshare. Each split method can hold out different slices.</p>
      <div className="research-table"><table>
        <thead><tr><th scope="col">Metric</th><th scope="col">Patient-grouped</th><th scope="col">Image-level</th><th scope="col">Change</th></tr></thead>
        <tbody>{metrics.map((row) => <tr key={row.metric}>
          <th scope="row">{labels[row.metric]}</th><td>{e05Score(row.grouped)}</td><td>{e05Score(row.image_level)}</td><td>{points(row.delta)}</td>
        </tr>)}</tbody>
      </table></div>
    </section>
  );
}

function LeakageExplorer({ cnn, resnet, dataset }) {
  const [model, setModel] = useState('cnn');
  const [metric, setMetric] = useState('macro_f1');
  const [view, setView] = useState('both');
  const groupedLabel = dataset === 'figshare' ? 'Patient-grouped' : 'Duplicate-grouped';
  const cnnMetric = metric === 'accuracy' ? 'acc' : metric;
  const current = (model === 'resnet18' ? resnet.find((row) => row.metric === metric) : null)
    ?? { grouped: cnn?.[`clean_${cnnMetric}_mean`], image_level: cnn?.[`leaky_${cnnMetric}_mean`], delta: cnn?.[`delta_${cnnMetric}`] };
  const splits = [
    ['grouped', groupedLabel, current.grouped],
    ['image_level', 'Image-level', current.image_level],
  ];
  if (current.grouped == null || current.image_level == null) return null;
  return (
    <section className="leakage-explorer" aria-labelledby="leakage-explorer-title">
      <h3 id="leakage-explorer-title">Explore the split effect</h3>
      <p>Compare held-out scores for the selected experiment. Split methods can hold out different slices.</p>
      <div className="leakage-filters">
        <div className="field"><label htmlFor="leakage-model">Model</label>
          <select id="leakage-model" value={model} onChange={(event) => setModel(event.target.value)}>
            <option value="cnn">Custom CNN</option>
            {resnet.length > 0 && <option value="resnet18">ResNet18</option>}
          </select>
        </div>
        <div className="field"><label htmlFor="leakage-metric">Metric</label>
          <select id="leakage-metric" value={metric} onChange={(event) => setMetric(event.target.value)}>
            <option value="macro_f1">Macro-F1</option><option value="accuracy">Accuracy</option>
          </select>
        </div>
        <div className="field"><label htmlFor="leakage-view">Split view</label>
          <select id="leakage-view" value={view} onChange={(event) => setView(event.target.value)}>
            <option value="both">Both splits</option><option value="grouped">{groupedLabel}</option><option value="image_level">Image-level</option>
          </select>
        </div>
      </div>
      <div className="leakage-bars" aria-live="polite">
        {splits.filter(([id]) => view === 'both' || view === id).map(([id, label, score]) => (
          <div key={id} className={`leakage-bar leakage-bar-${id}`}>
            <span>{label}</span><strong>{e05Score(score)}</strong>
            <meter min="0" max="1" value={score} aria-label={`${label} score`} />
          </div>
        ))}
        {view === 'both' && <p>Image-level minus grouped <strong>{points(current.delta)}</strong></p>}
      </div>
    </section>
  );
}

function ReliabilityEvidence({ figures, failureExamples, classIntervals }) {
  return (
    <section aria-labelledby="reliability-title">
      <h3 id="reliability-title">Reliability</h3>
      <p>Risk–coverage curves show how errors among accepted predictions change as the model abstains more often. The robustness curves show sensitivity to changes such as blur.</p>
      <div className="research-figures">
        {figures.map(({ path, label }) => (
          <figure key={path}>
            <a href={apiPath(path)} aria-label={`Open chart for ${label}`}><img src={apiPath(path)} alt={label} loading="lazy" /></a>
            <figcaption>{label}</figcaption>
          </figure>
        ))}
      </div>
      {classIntervals.length > 0 && <>
        <h4>Figshare demo checkpoints by tumour class</h4>
        <p>Held-out slice F1 with 95% intervals from resampling patient groups. Fold 0, seed 42.</p>
        <div className="research-table"><table>
          <thead><tr><th scope="col">Model</th><th scope="col">Class</th><th scope="col">Slices</th><th scope="col">F1</th><th scope="col">95% interval</th></tr></thead>
          <tbody>{classIntervals.map((row) => <tr key={`${row.model}/${row.class}`}>
            <th scope="row">{displayModel[row.model]}</th><td>{row.class}</td><td>{row.support}</td>
            <td>{e05Score(row.f1)}</td><td>{e05Score(row.f1_ci_low)} to {e05Score(row.f1_ci_high)}</td>
          </tr>)}</tbody>
        </table></div>
      </>}
      {failureExamples.length > 0 && <>
        <h4>Confident mistakes on Figshare</h4>
        <div className="research-figures">{failureExamples.map(({ path, model }) => (
          <figure key={model}>
            <a href={apiPath(path)}><img src={apiPath(path)} alt={`${displayModel[model]} misclassification with MRI and attribution maps`} loading="lazy" /></a>
            <figcaption>{displayModel[model]}</figcaption>
          </figure>
        ))}</div>
      </>}
    </section>
  );
}

export function ModelLab() {
  const { data, error } = useResearch('/results/summary');
  const [dataset, setDataset] = useState('figshare');
  const rows = data?.models.filter((row) => row.dataset === dataset) ?? [];
  const patients = data?.patient_runs?.filter((row) => row.dataset === dataset) ?? [];
  const pilotEnsembles = data?.pilot_ensembles?.filter((row) => row.dataset === dataset) ?? [];
  return (
    <section className="lab-content" aria-labelledby="model-lab-title">
      <h2 id="model-lab-title">Model Lab</h2>
      <p>Compare held-out results on the frozen grouped splits. Scores are mean ± standard deviation across available runs.</p>
      <div className="field">
        <label htmlFor="model-lab-dataset">Dataset</label>
        <select id="model-lab-dataset" value={dataset} onChange={(event) => setDataset(event.target.value)}>
          <option value="figshare">Figshare</option><option value="kaggle">Kaggle</option>
        </select>
      </div>
      {!data && <p role="status">{error || 'Loading model results…'}</p>}
      {data && (
        <>
          <div className="research-table">
            <table>
              <thead><tr><th scope="col">Model</th><th scope="col">Runs</th><th scope="col">Accuracy</th><th scope="col">Macro-F1</th><th scope="col">Balanced accuracy</th><th scope="col"><abbr title="Expected calibration error">ECE</abbr></th></tr></thead>
              <tbody>{rows.map((row) => (
                <tr key={row.model}>
                  <th scope="row">{displayModel[row.model]}</th><td>{row.runs}</td>
                  <td>{meanWithSpread(row.accuracy, row.accuracy_sd)}</td>
                  <td>{meanWithSpread(row.macro_f1, row.macro_f1_sd)}</td>
                  <td>{meanWithSpread(row.balanced_accuracy, row.balanced_accuracy_sd)}</td>
                  <td>{meanWithSpread(row.ece_15, row.ece_15_sd)}</td>
                </tr>
              ))}
                {pilotEnsembles.map((row) => <tr key={`pilot/${row.fold}/${row.seed}`}>
                  <th scope="row">Three-model average · pilot fold {row.fold}, seed {row.seed}</th>
                  <td>1</td><td>{percent(row.accuracy)}</td><td>{percent(row.macro_f1)}</td><td>—</td><td>—</td>
                </tr>)}
              </tbody>
            </table>
          </div>
          {pilotEnsembles.length > 0 && <p>The pilot row averages the three training runs’ raw probabilities on their shared held-out slices.</p>}
          <LeakageExplorer key={dataset} dataset={dataset} cnn={data.e05_custom_cnn?.find((row) => row.dataset === dataset)}
            resnet={dataset === 'figshare' ? data.e05_resnet18_figshare ?? [] : []} />
          <LeakageComparison row={data.e05_custom_cnn?.find((row) => row.dataset === dataset)} dataset={dataset} />
          {dataset === 'figshare' && data.e05_resnet18_figshare?.length > 0 && <ResNetSplitComparison metrics={data.e05_resnet18_figshare} />}
          {patients.length > 0 && <section>
            <h3>Figshare patient aggregation</h3>
            <p>Each patient receives one prediction by averaging the probabilities of their held-out slices.</p>
            <div className="research-table"><table>
              <thead><tr><th scope="col">Model and run</th><th scope="col">Slices / patients</th><th scope="col">Slice accuracy / macro-F1</th><th scope="col">Patient accuracy / macro-F1</th></tr></thead>
              <tbody>{patients.map((row) => <tr key={`${row.cohort}/${row.model}/${row.fold}/${row.seed}`}>
                <th scope="row">{displayModel[row.model]} · {row.cohort}, fold {row.fold}, seed {row.seed}</th>
                <td>{row.n_slices} / {row.n_patients}</td>
                <td>{percent(row.slice_accuracy)} / {percent(row.slice_macro_f1)}</td>
                <td>{percent(row.patient_accuracy)} / {percent(row.patient_macro_f1)}</td>
              </tr>)}</tbody>
            </table></div>
          </section>}
          <div className="research-figures">
            {rows.filter((row) => row.confusion_figure).map((row) => (
              <figure key={row.model}>
                <img src={apiPath(row.confusion_figure)} alt={`${displayModel[row.model]} confusion matrix`} loading="lazy" />
                <figcaption>{displayModel[row.model]}</figcaption>
              </figure>
            ))}
          </div>
          <TrainingCurves curves={data.curves.filter((curve) => curve.run_id.startsWith(dataset))} key={dataset} />
          {data.reliability_figures?.length > 0 && <ReliabilityEvidence
            figures={data.reliability_figures}
            failureExamples={data.failure_examples ?? []}
            classIntervals={data.demo_class_intervals ?? []}
          />}
          <ResearchEvidence dataset={dataset} />
        </>
      )}
    </section>
  );
}

function DetailedAudit({ leakage }) {
  const cross = leakage.cross_dataset_overlap_primary;
  const figshare = leakage.figshare_primary;
  const thresholds = [['Exact match', leakage.kaggle_exact], [`Primary · ${leakage.primary_phash_threshold} pHash bits`, leakage.kaggle_primary], ['Sensitivity · 6 pHash bits', leakage.kaggle_T6]];
  return (
    <section aria-labelledby="audit-detail-title">
      <h3 id="audit-detail-title">Duplicate and label audit</h3>
      <p>The comparison uses the original Kaggle train and test folders. Each threshold includes exact matches.</p>
      <div className="research-table"><table>
        <thead><tr><th scope="col">Match rule</th><th scope="col">Duplicate groups</th><th scope="col">Test images with a training match</th><th scope="col">Groups with conflicting labels</th></tr></thead>
        <tbody>{thresholds.filter(([, row]) => row).map(([label, row]) => <tr key={label}>
          <th scope="row">{label}</th><td>{count(row.n_dup_clusters)}</td>
          <td>{count(row.n_test_with_train_twin)} / {count(row.n_test_total)}</td><td>{count(row.n_label_conflict_clusters)}</td>
        </tr>)}</tbody>
      </table></div>
      {cross && <p>Across datasets, the primary rule found {count(cross.n_matching_pairs)} matching pairs involving {count(cross.n_unique_figshare_images)} Figshare images and {count(cross.n_unique_kaggle_images)} Kaggle images.</p>}
      {figshare && <p>Figshare had {count(figshare.n_cross_patient_dup_clusters)} duplicate groups spanning patient IDs and {count(figshare.n_label_conflict_clusters)} groups with conflicting labels at the primary threshold.</p>}
      <h4>Kaggle test images with a training match by class</h4>
      <div className="research-table"><table>
        <thead><tr><th scope="col">Class</th><th scope="col">Matched</th><th scope="col">Test images</th><th scope="col">Share matched</th></tr></thead>
        <tbody>{leakage.kaggle_cross_split_by_class?.map((row) => <tr key={row.label}>
          <th scope="row">{({ notumor: 'No tumour', ALL: 'All classes' })[row.label] ?? row.label}</th>
          <td>{count(row.n_test_leaked)}</td><td>{count(row.n_test_total)}</td><td>{percent(row.pct_test_leaked / 100)}</td>
        </tr>)}</tbody>
      </table></div>
    </section>
  );
}

export function DatasetLab() {
  const { data, error } = useResearch('/dataset/summary');
  const figshare = data?.dataset_card.figshare;
  const kaggle = data?.dataset_card.kaggle;
  const audit = data?.leakage.kaggle_primary;
  return (
    <section className="lab-content" aria-labelledby="dataset-lab-title">
      <h2 id="dataset-lab-title">Dataset Lab</h2>
      <p>Class balance, image dimensions, and duplicate matches from the two dataset audits.</p>
      {!data && <p role="status">{error || 'Loading dataset results…'}</p>}
      {data && (
        <>
          <div className="lab-cards dataset-cards">
            <article><h3>Figshare</h3><p>{count(figshare.total_images)} slices from {figshare.unique_patients} recorded patient IDs.</p>
              <p>{figshare.licence} · {count(figshare.corrupt_count)} corrupt images flagged</p></article>
            <article><h3>Kaggle</h3><p>{count(kaggle.total_images)} images. {count(audit.n_test_with_train_twin)} of {count(audit.n_test_total)} official test images had a training match at the audit threshold.</p>
              <p>{kaggle.licence} · {count(kaggle.corrupt_count)} corrupt images flagged</p></article>
          </div>
          <div className="research-table"><table>
            <caption>Class counts in the source datasets</caption>
            <thead><tr><th scope="col">Class</th><th scope="col">Figshare</th><th scope="col">Kaggle training folder</th><th scope="col">Kaggle test folder</th></tr></thead>
            <tbody>{Object.keys(kaggle.training_class_counts).map((label) => <tr key={label}>
              <th scope="row">{label === 'notumor' ? 'No tumour' : label}</th>
              <td>{count(figshare.class_counts[label])}</td>
              <td>{count(kaggle.training_class_counts[label])}</td>
              <td>{count(kaggle.testing_class_counts[label])}</td>
            </tr>)}</tbody>
          </table></div>
          <DetailedAudit leakage={data.leakage} />
          <div className="research-figures">
            {data.figures.map((path) => (
              <figure key={path}><img src={apiPath(path)} alt={path.split('/').at(-1).replace(/\.png$/, '').replaceAll('_', ' ')} loading="lazy" /></figure>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
