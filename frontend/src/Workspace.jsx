import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, ImageUp, Layers, ScanLine, X } from 'lucide-react';
import ScanResults from './ScanResults.jsx';
import EvaluationLab from './EvaluationLab.jsx';
import MultiDatasetTrainer from './MultiDatasetTrainer.jsx';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';

const tabs = [
  { id: 'analysis', label: 'MRI Analysis', icon: ScanLine },
  { id: 'models', label: 'Model Lab', icon: Layers },
];

const models = [
  { id: 'cnn', name: 'Custom CNN', role: 'Baseline', description: '4-stage single-channel convolutional network trained from scratch on Kaggle MRI slices.' },
  { id: 'resnet18', name: 'ResNet18', role: 'Transfer learning', description: 'ImageNet-pretrained residual network fine-tuned for 4-class Kaggle MRI classification.' },
  { id: 'mobilenetv2', name: 'MobileNetV2', role: 'Lightweight transfer learning', description: 'Compact pretrained convolutional network for accuracy and latency comparisons.' },
  { id: 'convnextv2_tiny', name: 'ConvNeXt V2-Tiny', role: 'Modern ConvNet', description: 'Global Response Normalization (GRN) convolutional architecture suited for MedCAM explainability.' },
  { id: 'medvit_v2', name: 'MedViT V2', role: 'Medical hybrid Transformer', description: 'KAN-integrated hierarchical CNN/Transformer with Dilated Neighborhood Attention.' },
  { id: 'mobilenetv4_conv_medium', name: 'MobileNetV4-Conv-Medium', role: 'Efficient modern ConvNet', description: 'High-accuracy, low-latency architecture benchmarked with MedCAM explanations.' },
  { id: 'dinov3_convnext_tiny', name: 'DINOv3 ConvNeXt-Tiny', role: 'Foundation backbone', description: 'Self-supervised DINOv3 vision foundation backbone adapted for brain MRI.' },
];

const names = Object.fromEntries(models.map(({ id, name }) => [id, name]));
function Analysis({ sample, setSample, available, trainingStatus }) {
  const trainedModel = trainingStatus?.trainedModel;
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [model, setModel] = useState('mobilenetv2');
  const [results, setResults] = useState(null);
  const [busy, setBusy] = useState(false);
  const [overlaid, setOverlaid] = useState(false);
  const input = useRef(null);
  const uploadRequest = useRef(0);
  const active = useRef(null);

  function reset() {
    active.current?.abort();
    setResults(null);
    setOverlaid(false);
    setBusy(false);
    setError('');
  }
  useEffect(() => () => active.current?.abort(), []);

  async function run(compare) {
    const controller = new AbortController();
    active.current = controller;
    const { signal } = controller;
    setBusy(true);
    setError('');
    setResults(null);
    setOverlaid(false);
    try {
      let body = file;
      if (sample) {
        const example = await fetch('/api/sample', { signal });
        if (!example.ok) throw new Error('Local sample unavailable. Choose a scan instead.');
        body = await example.blob();
      }
      const query = new URLSearchParams({ all_seeds: 'true' });
      if (!compare) query.set('model', model);
      const endpoint = (compare ? '/api/compare?' : '/api/predict?') + query;
      const response = await fetch(endpoint, { method: 'POST', body, signal });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail?.message || data.detail || 'Could not run the models.');
      if (data.seeds?.join(',') !== '42,123,2026') throw new Error('Restart the server to load all three training seeds.');
      if (!signal.aborted) setResults(data);
    } catch (err) {
      if (!signal.aborted) setError(err instanceof TypeError || err instanceof SyntaxError
        ? 'Cannot reach the local inference API. Start the server and retry.' : err.message);
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function normalizeUploadFile(nextFile, bitmap) {
    const isDirectSupported =
      ['image/png', 'image/jpeg'].includes(nextFile.type) && nextFile.size <= 9 * 1024 * 1024;
    if (isDirectSupported) return nextFile;
    const maxDim = 1600;
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0, width, height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    if (!blob) return nextFile;
    const baseName = nextFile.name.replace(/\.[^.]+$/, '') || 'mri-scan';
    return new File([blob], `${baseName}.jpg`, { type: 'image/jpeg' });
  }

  async function selectFile(nextFile) {
    if (!nextFile) return;
    const request = ++uploadRequest.current;
    reset();
    setFile(null);
    setSample(false);

    if (nextFile.type && !nextFile.type.startsWith('image/')) {
      setError('Choose a PNG, JPEG, WebP, or other standard image file.');
      return;
    }
    if (nextFile.size > 25 * 1024 * 1024) {
      setError('Choose an image under 25 MB.');
      return;
    }

    try {
      const bitmap = await createImageBitmap(nextFile);
      const prepared = await normalizeUploadFile(nextFile, bitmap);
      bitmap.close();
      if (request !== uploadRequest.current) return;
      if (prepared.size > 10 * 1024 * 1024) {
        setError('Converted image exceeds 10 MB. Choose a smaller scan.');
        return;
      }
      setFile(prepared);
      setSample(false);
    } catch {
      if (request === uploadRequest.current) setError('This image could not be opened.');
    }
  }

  function openSample() {
    uploadRequest.current += 1;
    setFile(null);
    reset();
    setSample(true);
  }

  function clearPreview() {
    uploadRequest.current += 1;
    setFile(null);
    setSample(false);
    reset();
  }

  const image = sample && available ? '/api/sample' : preview;
  const selectedResult = results?.models.find(row => row.id === model);
  const overlay = selectedResult?.overlay;

  return (
    <>
    <div className="analysis-grid">
      <section className="analysis-controls" aria-labelledby="analysis-title">
        <h2 id="analysis-title">Add a scan</h2>
        <p>Use one de-identified brain MRI slice. Avoid screenshots, montages and annotations.</p>
        <input
          ref={input}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/gif,image/avif,image/*"
          hidden
          onChange={(event) => {
            void selectFile(event.target.files?.[0]);
            event.target.value = '';
          }}
        />
        <button
          className={`upload ${dragging ? 'is-dragging' : ''}`}
          type="button"
          onClick={() => input.current.click()}
          onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            void selectFile(event.dataTransfer.files[0]);
          }}
        >
          <ImageUp size={21} aria-hidden="true" />
          <span><strong>Choose or drop a scan</strong><small>PNG, JPEG, or WebP · up to 25 MB before conversion</small></span>
        </button>
        {available && <button className="text-button" type="button" onClick={openSample}>Use example scan</button>}
        {sample && available === false && <p>Example scan unavailable. Choose a local file above.</p>}
        {error && <p className="error" role="alert">{error}</p>}
        <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" value={model} onChange={(event) => { reset(); setModel(event.target.value); }}>
            {models.map(({ name, id }) => <option value={id} key={id}>{name}</option>)}
          </select>
        </div>
        <div className="seed-summary">
          <strong>{trainedModel ? 'Multi-dataset trained' : trainingStatus ? 'Local screening' : 'All seeds'}</strong>
          <span>{trainedModel ? `${trainedModel.datasetCount} datasets · ${trainedModel.sampleCount} scans` : '42 · 123 · 2026'}</span>
          <small>
            {trainedModel
              ? `Trained across ${trainedModel.datasetCount} dataset(s) (${(trainedModel.accuracy * 100).toFixed(1)}% base${trainedModel.cnnAccuracy != null ? ` · ${(trainedModel.cnnAccuracy * 100).toFixed(1)}% Custom CNN` : ''}) with foreground Z-score normalization and H-flip TTA.`
              : trainingStatus
                ? 'The example slice uses published benchmark results. Uploaded scans use local screening.'
                : 'Each model averages three predictions with equal weight.'}
          </small>
        </div>
        <div className="run-actions">
          <button className="primary" disabled={!image || busy} onClick={() => run(false)}>Run model <ArrowRight size={16} aria-hidden="true" /></button>
          <button className="text-button" disabled={!image || busy} onClick={() => run(true)}>Compare all 7 models</button>
        </div>
        {busy && <p role="status">Averaging three seeds per model… The first run may take longer.</p>}
      </section>

      <section className="preview" aria-labelledby="preview-title">
        <header className="preview-header">
          <h3 id="preview-title">Scan preview</h3>
          {image && (
            <button className="icon-button" type="button" onClick={clearPreview} aria-label="Remove scan">
              <X size={18} aria-hidden="true" />
            </button>
          )}
        </header>
        <div className="preview-body">
          {image ? (
            <>
              <img src={overlaid && overlay ? 'data:image/png;base64,' + overlay : image}
                alt={overlaid && overlay ? 'Grad-CAM overlay for ' + names[model] : 'Selected scan'} />
              <div className="preview-caption">
                <span aria-live="polite">{sample ? 'Kaggle test slice · Tr-gl_1022' : file?.name}</span>
                {overlay && (
                  <button className="overlay-button" type="button" aria-pressed={overlaid} onClick={() => setOverlaid(!overlaid)}>{overlaid ? 'Show original' : 'Show Grad-CAM'}</button>
                )}
              </div>
            </>
          ) : (
            <p className="preview-empty">No scan selected</p>
          )}
        </div>
        {results && <p className="preview-note" role="status">{overlay
          ? results.source === 'local-vision'
            ? 'Warm areas highlight regional asymmetry and focal intensity in your scan. Saliency maps do not outline a tumour.'
            : 'Warm areas influenced the top class across the three seeds. Grad-CAM does not outline a tumour.'
          : 'Heatmap unavailable for this result.'}</p>}
      </section>
    </div>
    {results && <ScanResults results={results} selected={model} names={names}
      select={id => { setModel(id); setOverlaid(true); }} />}
    </>
  );
}

function ModelLab({ metrics, study, trainingStatus, onTrainingStatusChange }) {
  return (
    <section className="lab-content" aria-labelledby="model-lab-title">
      <h2 id="model-lab-title">Model benchmarks</h2>
      <p>Three-seed predictions · 408 held-out images before screening. Related patient slices may cross partitions.</p>
      <div className="lab-cards">
        {models.map(({ id, name, role, description }) => (
          <article key={name}>
            <p className="eyebrow">{role}</p>
            <h3>{name}</h3>
            <p>{description}</p>
            <span className="pending"> {metrics?.[id] ? (metrics[id].accuracy * 100).toFixed(2) + '% accuracy · ' + metrics[id].f1.toFixed(4) + ' macro F1' : 'Metrics unavailable'}</span>
          </article>
        ))}
      </div>
      {trainingStatus && <MultiDatasetTrainer
        names={names}
        study={study}
        status={trainingStatus}
        onStatusChange={onTrainingStatusChange}
      />}
      <details className="evaluation-details">
        <summary>Detailed evaluation reports · original seed 42</summary>
        <EvaluationLab names={names} />
      </details>
    </section>
  );
}

export default function Workspace() {
  const query = new URLSearchParams(window.location.search);
  const [activeTab, setActiveTab] = useState(() => tabs.find(({ id }) => id === query.get('tab'))?.id ?? 'analysis');
  const [sample, setSample] = useState(() => query.get('example') === '1');

  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [study, setStudy] = useState(null);
  const [trainingStatus, setTrainingStatus] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    fetch('/api/health', options).then(r => r.json()).then(setHealth)
      .catch(() => { if (!controller.signal.aborted) setHealth({ sample: false }); });
    fetch('/api/results/summary?all_seeds=true', options).then(r => r.json()).then(setMetrics).catch(() => {});
    fetch('/api/results/study', options).then(r => r.ok ? r.json() : null).then(setStudy).catch(() => {});
    fetch('/api/training/status', options).then(r => r.ok ? r.json() : null).then(setTrainingStatus).catch(() => {});
    return () => controller.abort();
  }, []);

  function handleTabKey(event, index) {
    const nextIndex = {
      ArrowRight: (index + 1) % tabs.length,
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[event.key];
    if (nextIndex === undefined) return;
    event.preventDefault();
    const nextTab = tabs[nextIndex].id;
    setActiveTab(nextTab);
    document.getElementById(`tab-${nextTab}`).focus();
  }

  return (
    <div id="top">
      <a className="skip-link" href="#workspace">Skip to workspace</a>
      <SiteHeader workspace />
      <main className="workspace-band">
        <section id="workspace" className="workspace shell" aria-labelledby="workspace-title" tabIndex={-1}>
          <div className="workspace-heading">
            <h1 id="workspace-title">Research workspace</h1>
            {health && health.policy_version !== 1 && <p role="status">Analysis server unavailable</p>}
          </div>
          <div className="workspace-surface">
            <div className="tabs" role="tablist" aria-label="Research tools">
              {tabs.map(({ id, label, icon: Icon }, index) => (
                <button key={id} id={`tab-${id}`} role="tab" type="button"
                  aria-selected={activeTab === id} aria-controls={`panel-${id}`}
                  tabIndex={activeTab === id ? 0 : -1}
                  onClick={() => setActiveTab(id)}
                  onKeyDown={(event) => handleTabKey(event, index)}
                >
                  <Icon size={17} aria-hidden="true" /> {label}
                </button>
              ))}
            </div>
            <div id="panel-analysis" role="tabpanel" aria-labelledby="tab-analysis" hidden={activeTab !== 'analysis'}>
              <Analysis
                available={health?.sample}
                sample={sample}
                setSample={setSample}
                trainingStatus={trainingStatus}
              />
            </div>
            <div id="panel-models" role="tabpanel" aria-labelledby="tab-models" hidden={activeTab !== 'models'} tabIndex={0}>
              <ModelLab
                metrics={metrics}
                study={study}
                trainingStatus={trainingStatus}
                onTrainingStatusChange={setTrainingStatus}
              />
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
