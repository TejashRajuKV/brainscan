import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowLeft, ArrowRight, ArrowUpRight, Crosshair, Database, FlaskConical, ImageUp, Layers, ScanLine, X } from 'lucide-react';
import illustration from './assets/brain-illustration.webp';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';

const tabs = [
  { id: 'analysis', label: 'MRI Analysis', icon: ScanLine },
  { id: 'models', label: 'Model Lab', icon: Layers },
  { id: 'datasets', label: 'Dataset Lab', icon: Database },
];

const models = [
  { name: 'Custom CNN', role: 'Baseline', description: 'Single-channel convolutional network trained on MRI slices.' },
  { name: 'ResNet18', role: 'Transfer learning', description: 'ImageNet-pretrained residual network fine-tuned for MRI classification.' },
  { name: 'MobileNetV2', role: 'Lightweight transfer learning', description: 'Compact pretrained network for accuracy and inference-cost comparisons.' },
];

const datasets = [
  { name: 'Figshare', track: 'Three-class track', classes: ['Glioma', 'Meningioma', 'Pituitary'], detail: 'Patient-level splits keep slices from the same patient together. Tumour masks support the Grad-CAM overlap study.' },
  { name: 'Kaggle', track: 'Four-class track', classes: ['Glioma', 'Meningioma', 'Pituitary', 'No tumour'], detail: 'Duplicate groups keep exact and near-duplicate images together. Patient IDs are unavailable for this track.' },
];

function Analysis({ sample, setSample }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [model, setModel] = useState(models[0].name);
  const [overlaid, setOverlaid] = useState(true);
  const input = useRef(null);
  const uploadRequest = useRef(0);

  useEffect(() => {
    if (sample) {
      uploadRequest.current += 1;
      setFile(null);
      setError('');
      setOverlaid(true);
    }
  }, [sample]);

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function selectFile(nextFile) {
    if (!nextFile) return;
    const request = ++uploadRequest.current;
    setError('');

    if (!['image/png', 'image/jpeg'].includes(nextFile.type)) {
      setError('Choose a PNG or JPEG image.');
      return;
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError('Choose an image under 10 MB.');
      return;
    }

    try {
      const bitmap = await createImageBitmap(nextFile);
      bitmap.close();
      if (request !== uploadRequest.current) return;
      setFile(nextFile);
      setSample(false);
    } catch {
      if (request === uploadRequest.current) setError('This image could not be opened.');
    }
  }

  function openSample() {
    uploadRequest.current += 1;
    setFile(null);
    setError('');
    setOverlaid(true);
    setSample(true);
  }

  function clearPreview() {
    uploadRequest.current += 1;
    setFile(null);
    setSample(false);
    setError('');
  }

  const image = sample ? illustration : preview;

  return (
    <div className="analysis-grid">
      <section className="analysis-controls" aria-labelledby="analysis-title">
        <h2 id="analysis-title">MRI Analysis</h2>
        <p>Preview a local scan or explore an illustrative example.</p>
        <input
          ref={input}
          type="file"
          accept="image/png,image/jpeg"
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
          <span><strong>Choose or drop a scan</strong><small>PNG or JPEG · up to 10 MB</small></span>
          <ArrowUpRight size={16} aria-hidden="true" />
        </button>
        {error && <p className="error" role="alert">{error}</p>}
        <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" value={model} onChange={(event) => setModel(event.target.value)}>
            {models.map(({ name }) => <option key={name}>{name}</option>)}
          </select>
        </div>
        <button className="text-button" type="button" onClick={openSample}>
          Load illustrative example <ArrowRight size={15} aria-hidden="true" />
        </button>
      </section>

      <section className="preview" aria-labelledby="preview-title">
        <header className="preview-header">
          <h3 id="preview-title"><Activity size={16} aria-hidden="true" /> Scan viewer</h3>
          {image && (
            <button className="icon-button" type="button" onClick={clearPreview} aria-label="Clear scan viewer">
              <X size={18} aria-hidden="true" />
            </button>
          )}
        </header>
        <div className="preview-body">
          {image ? (
            <>
              <img className={sample && !overlaid ? 'grayscale' : undefined} src={image} alt={sample ? 'Illustrative axial brain scan' : 'Selected image preview'} />
              <div className="preview-caption">
                <span aria-live="polite">{sample ? 'Illustration · no model output' : file?.name}</span>
                {sample && (
                  <button className="overlay-button" type="button" aria-pressed={overlaid} onClick={() => setOverlaid(!overlaid)}>Show colour</button>
                )}
              </div>
            </>
          ) : (
            <div className="preview-empty">
              <Crosshair size={38} strokeWidth={1} aria-hidden="true" />
              <p>No scan selected</p>
            </div>
          )}
        </div>
        <p className="preview-note" role="status">Model predictions will be available when the inference API is connected.</p>
      </section>
    </div>
  );
}

function ModelLab() {
  return (
    <section className="lab-content" aria-labelledby="model-lab-title">
      <h2 id="model-lab-title">Model Lab</h2>
      <p>Compare model performance on the same frozen splits once experiment results are available.</p>
      <div className="lab-cards">
        {models.map(({ name, role, description }) => (
          <article key={name}>
            <Layers size={21} aria-hidden="true" />
            <p className="eyebrow">{role}</p>
            <h3>{name}</h3>
            <p>{description}</p>
            <span className="pending">Awaiting experiment results</span>
          </article>
        ))}
      </div>
    </section>
  );
}

function DatasetLab() {
  return (
    <section className="lab-content" aria-labelledby="dataset-lab-title">
      <h2 id="dataset-lab-title">Dataset Lab</h2>
      <p>Explore the two dataset tracks and how each limits leakage across splits.</p>
      <div className="lab-cards dataset-cards">
        {datasets.map(({ name, track, classes, detail }) => (
          <article key={name}>
            <Database size={21} aria-hidden="true" />
            <p className="eyebrow">{track}</p>
            <h3>{name}</h3>
            <p>{detail}</p>
            <ul className="class-list">{classes.map((label) => <li key={label}>{label}</li>)}</ul>
          </article>
        ))}
      </div>
    </section>
  );
}

export default function Workspace() {
  const query = new URLSearchParams(window.location.search);
  const [activeTab, setActiveTab] = useState(() => tabs.find(({ id }) => id === query.get('tab'))?.id ?? 'analysis');
  const [sample, setSample] = useState(() => query.get('example') === '1');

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
          <a className="workspace-back" href="/"><ArrowLeft size={15} aria-hidden="true" /> Back to overview</a>
          <div className="workspace-heading">
            <h1 id="workspace-title">Research workspace</h1>
            <p><FlaskConical size={15} aria-hidden="true" /> Frontend preview</p>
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
              <Analysis sample={sample} setSample={setSample} />
            </div>
            <div id="panel-models" role="tabpanel" aria-labelledby="tab-models" hidden={activeTab !== 'models'} tabIndex={0}>
              <ModelLab />
            </div>
            <div id="panel-datasets" role="tabpanel" aria-labelledby="tab-datasets" hidden={activeTab !== 'datasets'} tabIndex={0}>
              <DatasetLab />
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
