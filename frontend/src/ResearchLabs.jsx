import React, { useState } from 'react';
import { apiPath, percent, useResearch } from './researchApi.js';
import './researchLabs.css';

const displayModel = { cnn: 'Custom CNN', custom_cnn: 'Custom CNN', resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2', ensemble: 'Three-model average' };
const meanWithSpread = (value, sd) => sd == null ? percent(value) : `${percent(value)} ± ${percent(sd)}`;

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
          {curves.map(({ run_id: id, label }, index) => <option key={id} value={index}>{label || id}</option>)}
        </select>
      </div>
      <svg viewBox="0 0 620 165" role="img" aria-label="Training and validation macro-F1 by epoch, from 0 to 100 percent">
        <path d="M30 20V140H590" fill="none" stroke="currentColor" strokeOpacity=".35" />
        <polyline points={points('train_macro_f1')} fill="none" stroke="#82cee6" strokeWidth="2.5" />
        <polyline points={points('val_macro_f1')} fill="none" stroke="#dcf68a" strokeWidth="2.5" />
        <text x="7" y="25" fill="currentColor" fontSize="12">1.0</text>
        <text x="7" y="143" fill="currentColor" fontSize="12">0.0</text>
        <text x="30" y="158" fill="currentColor" fontSize="12">1</text>
        <text x="570" y="158" fill="currentColor" fontSize="12">{history.at(-1).epoch}</text>
      </svg>
      <p><span>Training macro-F1</span> <span>Validation macro-F1</span></p>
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
              <thead><tr><th scope="col">Model</th><th scope="col">Runs</th><th scope="col">Accuracy</th><th scope="col">Macro-F1</th></tr></thead>
              <tbody>{rows.map((row) => (
                <tr key={row.model}>
                  <th scope="row">{displayModel[row.model]}</th><td>{row.runs}</td>
                  <td>{meanWithSpread(row.accuracy, row.accuracy_sd)}</td>
                  <td>{meanWithSpread(row.macro_f1, row.macro_f1_sd)}</td>
                </tr>
              ))}
                {pilotEnsembles.map((row) => <tr key={`pilot/${row.fold}/${row.seed}`}>
                  <th scope="row">Three-model average · pilot fold {row.fold}, seed {row.seed}</th>
                  <td>1</td><td>{percent(row.accuracy)}</td><td>{percent(row.macro_f1)}</td>
                </tr>)}
              </tbody>
            </table>
          </div>
          {pilotEnsembles.length > 0 && <p>The pilot row averages the three training runs’ raw probabilities on their shared held-out slices.</p>}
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
        </>
      )}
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
            <article><h3>Figshare</h3><p>{figshare.total_images.toLocaleString()} slices from {figshare.unique_patients} recorded patient IDs.</p></article>
            <article><h3>Kaggle</h3><p>{kaggle.total_images.toLocaleString()} images. {audit.n_test_with_train_twin} of {audit.n_test_total.toLocaleString()} official test images had a training match at the audit threshold.</p></article>
          </div>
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
