import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowLeft, ArrowRight, ArrowUpRight, Crosshair, Database, FlaskConical, ImageUp, Layers, ScanLine, X } from 'lucide-react';
import illustration from './assets/brain-illustration.webp';
import { DatasetLab, ModelLab } from './ResearchLabs.jsx';
import { percent, requestResearch, useResearch } from './researchApi.js';
import { downloadFile, predictionReport } from './predictionReport.js';
import { cleanScan, predictionCsv } from './scanUpload.js';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';

const tabs = [
  { id: 'analysis', label: 'MRI Analysis', icon: ScanLine },
  { id: 'models', label: 'Model Lab', icon: Layers },
  { id: 'datasets', label: 'Dataset Lab', icon: Database },
];

const modelNames = { cnn: 'Custom CNN', resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2' };
const explanationNames = { gradcam: 'Grad-CAM', occlusion: 'Occlusion' };
const className = (label) => label === 'notumor' ? 'No tumour' : label;

function SelectiveMetrics({ result }) {
  const metrics = result.selective_metrics;
  if (!metrics) return null;
  const risk = (accuracy) => percent(accuracy == null ? null : 1 - accuracy);
  return <>
    <p>Confidence threshold {percent(result.threshold)}. Across {metrics.n_test} held-out slices, the confidence rule accepted {percent(metrics.test_coverage)} with {risk(metrics.test_accepted_accuracy)} error among accepted predictions.</p>
    {metrics.image_screen && <p>With image screening, coverage was {percent(metrics.image_screen.test_coverage)} and error among accepted predictions was {risk(metrics.image_screen.test_accepted_accuracy)}.</p>}
  </>;
}

function ClassScores({ result }) {
  return <ul className="class-scores">{result.classes.map((label, index) => (
    <li key={label}><span>{className(label)}</span><strong>{percent(result.probabilities[index])}</strong></li>
  ))}</ul>;
}

function TrustPanel({ screening }) {
  return <details open>
    <summary>How to trust this result</summary>
    <p>Confidence is the score of the top class. When calibration is available, scores are adjusted using held-out validation slices. They can still be unreliable on unfamiliar images.</p>
    <p>{screening ? 'The image screen checks similarity to reference slices and may miss unfamiliar images.' : 'An image screen is unavailable for this dataset.'} Low calibrated confidence causes the model to abstain.</p>
    <p>Grad-CAM highlights regions that influenced the class score. Occlusion tests how the score changes when patches are covered. Both can highlight background and scan artefacts.</p>
  </details>;
}

function Analysis({ sample, setSample }) {
  const [scans, setScans] = useState([]);
  const file = scans[0]?.blob;
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const { data: availableModels, error: modelError } = useResearch('/models');
  const [selection, setSelection] = useState('');
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [batch, setBatch] = useState([]);
  const [overlay, setOverlay] = useState(null);
  const [pending, setPending] = useState('');
  const modelKey = (entry) => `${entry.dataset_track}/${entry.model_id}`;
  const chosen = availableModels?.find((entry) => modelKey(entry) === selection) ?? availableModels?.[0];
  const [overlaid, setOverlaid] = useState(true);
  const input = useRef(null);
  const uploadRequest = useRef(0);
  const analysisRequest = useRef(null);

  useEffect(() => () => analysisRequest.current?.abort(), []);

  function clearResult() {
    analysisRequest.current?.abort();
    analysisRequest.current = null;
    setResult(null);
    setComparison(null);
    setBatch([]);
    setOverlay(null);
    setPending('');
  }

  useEffect(() => {
    if (sample) {
      uploadRequest.current += 1;
      setScans([]);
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

  async function selectFiles(nextFiles) {
    if (!nextFiles.length) return;
    const request = ++uploadRequest.current;
    setError('');
    if (nextFiles.length > 20) {
      setError('Choose up to 20 scans per batch.');
      return;
    }
    try {
      const cleaned = [];
      for (const scan of nextFiles) {
        cleaned.push({ name: scan.name, blob: await cleanScan(scan) });
        if (request !== uploadRequest.current) return;
      }
      if (request !== uploadRequest.current) return;
      clearResult();
      setScans(cleaned);
      setSample(false);
    } catch (error) {
      if (request === uploadRequest.current) setError(error.message || 'This image could not be opened.');
    }
  }

  function openSample() {
    uploadRequest.current += 1;
    clearResult();
    setScans([]);
    setError('');
    setOverlaid(true);
    setSample(true);
  }

  function clearPreview() {
    uploadRequest.current += 1;
    clearResult();
    setScans([]);
    setSample(false);
    setError('');
  }

  async function analyze(method) {
    if (!file || !chosen) return;
    analysisRequest.current?.abort();
    const controller = new AbortController();
    analysisRequest.current = controller;
    setPending(method);
    setError('');
    function send(path, blob, explanation) {
      const data = new FormData();
      data.set('file', blob, 'scan.png');
      data.set('model_id', chosen.model_id);
      data.set('dataset_track', chosen.dataset_track);
      if (explanation) data.set('method', explanation);
      return requestResearch(path, { method: 'POST', body: data, signal: controller.signal });
    }
    try {
      if (method === 'batch') {
        const rows = [];
        for (const scan of scans) {
          try {
            rows.push({ ...(await send('/predict', scan.blob)), name: scan.name });
          } catch (error) {
            if (controller.signal.aborted) return;
            rows.push({ name: scan.name, ...chosen, error: error.message });
          }
          if (analysisRequest.current !== controller) return;
          setBatch([...rows]);
        }
        return;
      }
      if (method === 'report') {
        const explanation = result.abstained ? null : overlay ?? await send('/explain', file, 'gradcam');
        if (analysisRequest.current !== controller) return;
        exportReport(chosen.dataset_track, [{ ...result, ...explanation }]);
        return;
      }
      const response = await (method === 'predict' ? send('/predict', file)
        : method === 'compare' ? send('/compare', file) : send('/explain', file, method));
      if (analysisRequest.current !== controller) return;
      if (method === 'predict') setResult(response);
      else if (method === 'compare') setComparison(response);
      else setOverlay(response);
    } catch (error) {
      if (analysisRequest.current === controller && !controller.signal.aborted) setError(error.message);
    } finally {
      if (analysisRequest.current === controller) setPending('');
    }
  }

  function exportBatch() {
    downloadFile(predictionCsv(batch), 'text/csv;charset=utf-8', 'brainscan-predictions.csv');
  }

  function exportReport(dataset, records) {
    downloadFile(predictionReport(dataset, records), 'text/html;charset=utf-8', 'brainscan-research-report.html');
  }

  const image = sample ? illustration : overlay ? `data:image/png;base64,${overlay.overlay_png_base64}` : preview;

  return (
    <div className="analysis-grid">
      <section className="analysis-controls" aria-labelledby="analysis-title">
        <h2 id="analysis-title">MRI Analysis</h2>
        <p>Run a research model on a de-identified scan or open an illustrated example.</p>
        <input
          ref={input}
          type="file"
          accept="image/png,image/jpeg"
          multiple
          hidden
          onChange={(event) => {
            void selectFiles(Array.from(event.target.files ?? []));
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
            void selectFiles(Array.from(event.dataTransfer.files));
          }}
        >
          <ImageUp size={21} aria-hidden="true" />
          <span><strong>Choose or drop scans</strong><small>PNG or JPEG · 10 MB each · up to 20</small></span>
          <ArrowUpRight size={16} aria-hidden="true" />
        </button>
        <p className="upload-privacy">Use de-identified images. This browser removes metadata before upload, and the demo does not retain scans.</p>
        {error && <p className="error" role="alert">{error}</p>}
        <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" disabled={!chosen} value={chosen ? modelKey(chosen) : ''} onChange={(event) => {
            clearResult();
            setError('');
            setSelection(event.target.value);
          }}>
            {!chosen && <option value="">{modelError || (availableModels ? 'No checkpoints installed' : 'Loading models…')}</option>}
            {availableModels?.map((entry) => <option key={modelKey(entry)} value={modelKey(entry)}>
              {modelNames[entry.model_id]} · {entry.dataset_track === 'figshare' ? 'Figshare' : 'Kaggle'}
            </option>)}
            {availableModels?.length > 0 && ['figshare', 'kaggle'].flatMap((track) =>
              Object.entries(modelNames).filter(([id]) => !availableModels.some(
                (entry) => entry.dataset_track === track && entry.model_id === id
              )).map(([id, label]) => <option key={`missing/${track}/${id}`} disabled>
                {label} · {track === 'figshare' ? 'Figshare' : 'Kaggle'} · checkpoint unavailable
              </option>)
            )}
          </select>
        </div>
        {chosen?.image_screen && <p>Image screening is active for this dataset.</p>}
        <div className="analysis-result">
          <button className="text-button" type="button" disabled={scans.length !== 1 || !chosen || Boolean(pending)} onClick={() => void analyze('predict')}>
            {pending === 'predict' ? 'Analyzing…' : 'Run model'}
          </button>
          <button className="text-button" type="button" disabled={scans.length !== 1 || !chosen || Boolean(pending)} onClick={() => void analyze('compare')}>
            {pending === 'compare' ? 'Comparing…' : 'Compare models'}
          </button>
          {scans.length > 1 && <button className="text-button" type="button" disabled={!chosen || Boolean(pending)} onClick={() => { setBatch([]); void analyze('batch'); }}>
            {pending === 'batch' ? `Analyzing ${batch.length} of ${scans.length}…` : `Run batch of ${scans.length}`}
          </button>}
          {batch.length > 0 && (
            <div aria-live="polite">
              <ul>{batch.map((row, index) => <li key={index}><span>{row.name}</span><span>{row.error || (row.abstained ? 'Model abstained' : `${className(row.predicted)} · ${percent(row.confidence)}`)}</span></li>)}</ul>
              <button type="button" className="text-button" disabled={Boolean(pending)} onClick={exportBatch}>Export predictions as CSV</button>
            </div>
          )}
          {result && (
            <div aria-live="polite">
              {result.abstained ? <p role="status">Model abstained. Its score was below the validation threshold.</p> : <>
                <p>Model prediction <strong>{className(result.predicted)} · {percent(result.confidence)}</strong></p>
                <p>{result.calibrated ? 'Calibrated probabilities' : 'Uncalibrated model scores'}</p>
                <ClassScores result={result} />
              </>}
              <SelectiveMetrics result={result} />
              <button className="text-button" type="button" disabled={Boolean(pending)} onClick={() => void analyze('report')}>
                {pending === 'report' ? 'Preparing report…' : 'Download research report'}
              </button>
            </div>
          )}
        </div>
        {(result || comparison) && <TrustPanel screening={chosen?.image_screen} />}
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
              <img className={sample && !overlaid ? 'grayscale' : undefined} src={image} alt={sample ? 'Illustrative axial brain scan' : overlay ? `Selected scan with ${explanationNames[overlay.method]} overlay` : 'Selected image preview'} />
              <div className="preview-caption">
                <span aria-live="polite">{sample ? 'Illustration · no model output' : scans[0]?.name}</span>
                {sample && (
                  <button className="overlay-button" type="button" aria-pressed={overlaid} onClick={() => setOverlaid(!overlaid)}>Show colour</button>
                )}
                {result && !result.abstained && Object.entries(explanationNames).map(([method, label]) => (
                  <button key={method} className="overlay-button" type="button" disabled={Boolean(pending)}
                    aria-pressed={overlay?.method === method}
                    onClick={() => overlay?.method === method ? setOverlay(null) : void analyze(method)}>
                    {pending === method ? `Generating ${label}…` : `${overlay?.method === method ? 'Hide' : 'Show'} ${label}`}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <div className="preview-empty">
              <Crosshair size={38} strokeWidth={1} aria-hidden="true" />
              <p>No scan selected</p>
            </div>
          )}
        </div>
        <p className="preview-note">Research prototype · not for clinical use.</p>
      </section>
      {comparison && (
        <section className="model-comparison" aria-label="Side-by-side model outputs">
          <h3>Same scan · {comparison.dataset_track === 'figshare' ? 'Figshare' : 'Kaggle'}</h3>
          <div className="lab-cards">
            {Object.entries(modelNames).map(([id, name]) => {
              const record = comparison.models[id];
              return <article key={id}>
                <h4>{name}</h4>
                {record?.abstained ? <p>Model abstained at the validation threshold.</p> : record ? <>
                  <p>{className(record.predicted)} · {percent(record.confidence)}</p>
                  <p>{record.calibrated ? 'Calibrated probabilities' : 'Uncalibrated scores'}</p>
                  <ClassScores result={record} />
                  <SelectiveMetrics result={record} />
                  <img src={`data:image/png;base64,${record.overlay_png_base64}`} alt={`Grad-CAM for ${name}`} />
                </> : <p>Checkpoint unavailable</p>}
              </article>;
            })}
            {comparison.ensemble && <article>
              <h4>Three-model average</h4>
              <p>{className(comparison.ensemble.predicted)} · {percent(comparison.ensemble.confidence)}</p>
              <ClassScores result={comparison.ensemble} />
            </article>}
          </div>
          {!comparison.ensemble && <p>The average requires three available models and is withheld if any model abstains.</p>}
          <button className="text-button" type="button" onClick={() => exportReport(comparison.dataset_track,
            [...Object.values(comparison.models), ...(comparison.ensemble ? [comparison.ensemble] : [])])}>
            Download comparison report
          </button>
        </section>
      )}
    </div>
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
            <p><FlaskConical size={15} aria-hidden="true" /> Research prototype · not for clinical use</p>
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
