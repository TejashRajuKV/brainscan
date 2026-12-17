import React, { useRef, useState } from 'react';

const DATASET_PRESETS = [
  'Kaggle',
  'Figshare / Cheng',
  'BraTS',
  'IXI Controls',
  'Google Images',
  'GPT / Synthetic',
];

const CLASS_OPTIONS = [
  { id: 'glioma', label: 'Glioma' },
  { id: 'meningioma', label: 'Meningioma' },
  { id: 'notumor', label: 'No tumour' },
  { id: 'pituitary', label: 'Pituitary' },
];

const pct = (x) => (x == null ? '—' : `${(x * 100).toFixed(1)}%`);

async function prepareScanBlob(file) {
  if (['image/png', 'image/jpeg'].includes(file.type) && file.size <= 9 * 1024 * 1024) {
    return file;
  }
  const bitmap = await createImageBitmap(file);
  const maxDim = 1600;
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
  return blob || file;
}

export default function MultiDatasetTrainer({ names, study, status, onStatusChange }) {
  const [dataset, setDataset] = useState('Figshare / Cheng');
  const [customDataset, setCustomDataset] = useState('');
  const [label, setLabel] = useState('glioma');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const fileInputRef = useRef(null);

  const activeDataset = (dataset === '__custom__' ? customDataset : dataset).trim() || 'Custom Dataset';

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    setBusy(true);
    setError('');
    setMessage('');

    let added = 0;
    let latest = status;
    const failures = [];

    for (const file of files) {
      try {
        const body = await prepareScanBlob(file);
        const query = new URLSearchParams({
          label,
          dataset: activeDataset,
          filename: file.name,
        });
        const response = await fetch(`/api/training/sample?${query}`, {
          method: 'POST',
          body,
        });
        const data = await response.json();
        if (!response.ok) {
          failures.push(`${file.name}: ${data.detail || 'Rejected'}`);
        } else {
          latest = data;
          added += 1;
        }
      } catch {
        failures.push(`${file.name}: Could not read image`);
      }
    }

    if (latest) onStatusChange(latest);
    if (added > 0) {
      setMessage(
        `Added ${added} ${label} scan${added === 1 ? '' : 's'} under "${activeDataset}". Click Train multi-dataset model to update weights.`,
      );
    }
    if (failures.length > 0) {
      setError(failures.slice(0, 3).join(' · '));
    }
    setBusy(false);
  }

  async function handleTrain() {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const response = await fetch('/api/training/train', { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Training failed.');
      onStatusChange(data);
      const acc = (data.trainedModel.accuracy * 100).toFixed(1);
      const cnnAcc = data.trainedModel.cnnAccuracy != null
        ? (data.trainedModel.cnnAccuracy * 100).toFixed(1)
        : acc;
      setMessage(
        `Trained across ${data.trainedModel.datasetCount} dataset(s) and ${data.trainedModel.sampleCount} scans (${acc}% base · ${cnnAcc}% Custom CNN accuracy). MRI Analysis now uses these updated weights.`,
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleReset() {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const response = await fetch('/api/training/reset', { method: 'POST' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not reset training pool.');
      onStatusChange(data);
      setMessage('Cleared custom training pool and reverted to default multi-domain priors.');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const datasetNames = Object.keys(status?.datasets || {});
  const trained = status?.trainedModel;

  return (
    <div className="evaluation-lab">
      <section className="error-explorer" aria-labelledby="multi-train-title">
        <header className="explorer-header">
          <div>
            <h3 id="multi-train-title">Multi-dataset training</h3>
            <p>
              Combine labeled MRI scans from Kaggle, Figshare, BraTS, IXI, Google Images, or
              synthetic sets to calibrate the local analyzer across scanners without any API key.
            </p>
          </div>
        </header>

        <dl className="explorer-stats">
          <div>
            <dt>Training pool</dt>
            <dd>{status?.sampleCount ?? 0} scans</dd>
          </div>
          <div>
            <dt>Datasets</dt>
            <dd>{datasetNames.length}</dd>
          </div>
          <div>
            <dt>Trained accuracy</dt>
            <dd>{trained ? pct(trained.accuracy) : 'Base priors'}</dd>
          </div>
          <div>
            <dt>Custom CNN acc</dt>
            <dd>{trained?.cnnAccuracy != null ? pct(trained.cnnAccuracy) : 'Residual CNN'}</dd>
          </div>
        </dl>

        <div className="trainer-controls">
          <div className="explorer-model">
            <label htmlFor="train-dataset">Dataset source</label>
            <select
              id="train-dataset"
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              disabled={busy}
            >
              {DATASET_PRESETS.map((ds) => (
                <option key={ds} value={ds}>
                  {ds}
                </option>
              ))}
              <option value="__custom__">Custom dataset…</option>
            </select>
          </div>

          {dataset === '__custom__' && (
            <div className="explorer-model">
              <label htmlFor="train-dataset-custom">Custom dataset name</label>
              <input
                id="train-dataset-custom"
                type="text"
                value={customDataset}
                placeholder="e.g. Hospital Cohort C"
                onChange={(e) => setCustomDataset(e.target.value)}
                disabled={busy}
              />
            </div>
          )}

          <div className="explorer-model">
            <label htmlFor="train-label">Target class</label>
            <select
              id="train-label"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              disabled={busy}
            >
              {CLASS_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/gif,image/avif,image/*"
          multiple
          hidden
          onChange={(e) => {
            void handleFiles(e.target.files);
            e.target.value = '';
          }}
        />

        <div className="trainer-actions">
          <button
            type="button"
            className="primary"
            disabled={busy}
            onClick={() => fileInputRef.current.click()}
          >
            Add labeled MRI scans
          </button>
          <button
            type="button"
            className="text-button"
            disabled={busy || !(status?.sampleCount > 0)}
            onClick={handleTrain}
          >
            Train multi-dataset model
          </button>
          {(status?.sampleCount > 0 || trained) && (
            <button type="button" className="text-button" disabled={busy} onClick={handleReset}>
              Reset weights
            </button>
          )}
        </div>

        {message && (
          <p className="trainer-status" role="status">
            {message}
          </p>
        )}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        {(datasetNames.length > 0 || trained) && (
          <div className="explorer-tables">
            <div className="explorer-panel">
              <div className="explorer-panel-header">
                <h4>Pool distribution by dataset</h4>
                <p>Inverse dataset and class balancing weights each cohort equitably.</p>
              </div>
              <div className="evaluation-table">
                <table className="class-performance">
                  <thead>
                    <tr>
                      <th scope="col">Dataset</th>
                      <th scope="col">Scans</th>
                      <th scope="col">Train acc</th>
                      <th scope="col">CNN acc</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasetNames.map((ds) => (
                      <tr key={ds}>
                        <th scope="row">{ds}</th>
                        <td>{status.datasets[ds]}</td>
                        <td className="class-f1">
                          {trained?.datasetAccuracy?.[ds] != null
                            ? pct(trained.datasetAccuracy[ds])
                            : 'Pending'}
                        </td>
                        <td className="class-f1">
                          {trained?.cnnDatasetAccuracy?.[ds] != null
                            ? pct(trained.cnnDatasetAccuracy[ds])
                            : 'Pending'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="explorer-panel">
              <div className="explorer-panel-header">
                <h4>Pool distribution by class</h4>
                <p>Prior-anchored L2 regularization preserves unrepresented classes.</p>
              </div>
              <div className="evaluation-table">
                <table className="class-performance">
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Scans</th>
                    </tr>
                  </thead>
                  <tbody>
                    {CLASS_OPTIONS.map((opt) => (
                      <tr key={opt.id}>
                        <th scope="row">{opt.label}</th>
                        <td className="class-f1">{status?.classes?.[opt.id] ?? 0}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>

      {study?.byDataset?.length > 0 && (
        <section className="error-explorer" aria-labelledby="cross-dataset-title">
          <header className="explorer-header">
            <div>
              <h3 id="cross-dataset-title">Cross-dataset benchmark study</h3>
              <p>
                Measured generalization drop from single-dataset Kaggle training to External A &amp;
                External B cohorts, and accuracy recovery with foreground Z-score normalization.
              </p>
            </div>
          </header>

          <div className="explorer-panel" style={{ marginTop: '1rem' }}>
            <div className="evaluation-table" tabIndex={0} role="region" aria-labelledby="cross-dataset-title">
              <table className="class-performance">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">Internal Kaggle</th>
                    <th scope="col">External A</th>
                    <th scope="col">External B</th>
                    <th scope="col">Ext B + Z-score</th>
                  </tr>
                </thead>
                <tbody>
                  {study.byDataset.map((row) => {
                    const zRow = study.externalBZscore?.find((z) => z.model === row.model);
                    return (
                      <tr key={row.model}>
                        <th scope="row">{names[row.model] ?? 'Calibrated Ensemble'}</th>
                        <td>{pct(row.internal)}</td>
                        <td>{pct(row.external_a)}</td>
                        <td>{pct(row.external_b)}</td>
                        <td className="class-f1">
                          {zRow ? `${zRow.zscore.toFixed(1)}% (+${zRow.gain_pp.toFixed(1)} pp)` : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
