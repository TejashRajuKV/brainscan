import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowLeft, ArrowRight, ArrowUpRight, Crosshair, Database, FlaskConical, ImageUp, Layers, ScanLine, X } from 'lucide-react';
import illustration from './assets/brain-illustration.webp';
import { DatasetLab, ModelLab } from './ResearchLabs.jsx';
import { percent, requestResearch, useResearch } from './researchApi.js';
import { downloadFile, predictionReport } from './predictionReport.js';
import { cleanScan, predictionCsv } from './scanUpload.js';
import { SiteFooter, SiteHeader } from './SiteChrome.jsx';
import { ScanGallery, SegmentationViewer } from './ScanReview.jsx';

const tabs = [
  { id: 'analysis', label: 'MRI Analysis', icon: ScanLine },
  { id: 'models', label: 'Model Lab', icon: Layers },
  { id: 'datasets', label: 'Dataset Lab', icon: Database },
];

const modelNames = { cnn: 'Custom CNN', resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2' };
const explanationNames = { gradcam: 'Grad-CAM', occlusion: 'Occlusion' };
const className = (label) => label === 'notumor' ? 'No tumour' : label;
const tasks = {
  presence: { title: 'Tumour or no tumour?', track: 'kaggle', note: 'Kaggle models include a No tumour class.' },
  type: { title: 'Classify tumour type', track: 'figshare', note: 'Figshare models distinguish glioma, meningioma and pituitary tumour.' },
  segment: { title: 'View segmentation mask', track: 'figshare', note: 'Figshare U-Net estimates a mask for one brain MRI slice.' },
};

function withPresence(result, task) {
  if (task !== 'presence' || !result.classes?.includes('notumor')) return result;
  return { ...result, tumour_presence: result.abstained ? '' : result.predicted === 'notumor' ? 'No tumour' : 'Tumour present' };
}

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
  const previewScan = scans.find((scan) => scan.blob);
  const file = previewScan?.blob;
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const { data: availableModels, error: modelError, loading: loadingModels, reload: reloadModels } = useResearch('/models');
  const [selection, setSelection] = useState('');
  const [task, setTask] = useState('type');
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [batch, setBatch] = useState([]);
  const [overlay, setOverlay] = useState(null);
  const [segmentation, setSegmentation] = useState(null);
  const { data: segmentationStatus } = useResearch('/segmentation');
  const [pending, setPending] = useState('');
  const modelKey = (entry) => `${entry.dataset_track}/${entry.model_id}`;
  const supportedModels = availableModels?.filter((entry) => entry.dataset_track === tasks[task].track);
  const chosen = supportedModels?.find((entry) => modelKey(entry) === selection) ?? supportedModels?.[0];
  const canSegment = task === 'segment' && segmentationStatus?.available;
  const [overlaid, setOverlaid] = useState(true);
  const input = useRef(null);
  const analysisHeading = useRef(null);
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
    setSegmentation(null);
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
    clearResult();
    setScans([]);
    setSample(false);
    setError('');
    if (nextFiles.length > 20) {
      setError('Choose up to 20 scans per batch.');
      return;
    }
    const cleaned = [];
    for (const scan of nextFiles) {
      try {
        cleaned.push({ name: scan.name, blob: await cleanScan(scan) });
      } catch (error) {
        cleaned.push({ name: scan.name, error: error.message || 'This image could not be opened.' });
      }
      if (request !== uploadRequest.current) return;
    }
    if (cleaned.length === 1 && cleaned[0].error) setError(cleaned[0].error);
    else setScans(cleaned);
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

  function chooseTask(next) {
    if (task === next) return;
    uploadRequest.current += 1;
    clearResult();
    setError('');
    setSelection('');
    setTask(next);
  }

  async function runExample(example) {
    const request = ++uploadRequest.current;
    const exampleTask = example.task ?? task;
    const candidates = availableModels?.filter((entry) => entry.dataset_track === tasks[exampleTask].track);
    const model = example.model ? candidates?.find((entry) => modelKey(entry) === example.model)
      : candidates?.find((entry) => modelKey(entry) === selection) ?? candidates?.[0];
    clearResult();
    setScans([]);
    setSample(false);
    setError('');
    setTask(exampleTask);
    setSelection(model ? modelKey(model) : '');
    setPending('example');
    analysisHeading.current?.focus();
    try {
      const response = await fetch(example.image);
      if (!response.ok) throw new Error('The sample image could not be loaded.');
      const blob = await response.blob();
      if (uploadRequest.current !== request) return;
      setScans([{ ...example, name: example.title, blob }]);
      if (exampleTask === 'segment' ? !segmentationStatus?.available : !model) {
        setError('The checkpoint for this sample and task is unavailable.');
        setPending('');
        return;
      }
      await analyze(exampleTask === 'segment' ? 'segment' : 'predict', { blob, model, taskId: exampleTask, single: true });
    } catch (error) {
      if (uploadRequest.current === request) {
        setError(error.message || 'The sample image could not be loaded.');
        setPending('');
      }
    }
  }

  async function analyze(method, { blob = file, model = chosen, taskId = task, single = scans.length === 1 } = {}) {
    if (method === 'segment' ? !segmentationStatus?.available || !single || !blob
      : !model || (method === 'batch' ? scans.length < 2 : !blob)) return;
    analysisRequest.current?.abort();
    const controller = new AbortController();
    analysisRequest.current = controller;
    setPending(method);
    setError('');
    function send(path, inputBlob, explanation) {
      const data = new FormData();
      data.set('file', inputBlob, 'scan.png');
      if (path !== '/segment') {
        data.set('model_id', model.model_id);
        data.set('dataset_track', model.dataset_track);
      }
      if (explanation) data.set('method', explanation);
      return requestResearch(path, { method: 'POST', body: data, signal: controller.signal });
    }
    try {
      if (method === 'batch') {
        const rows = [];
        const identity = { model_id: model.model_id, dataset_track: model.dataset_track };
        for (const scan of scans) {
          try {
            rows.push(scan.error ? { ...identity, name: scan.name, error: scan.error }
              : { ...withPresence(await send('/predict', scan.blob), taskId), name: scan.name });
          } catch (error) {
            if (controller.signal.aborted) return;
            rows.push({ ...identity, name: scan.name, error: error.message });
          }
          if (analysisRequest.current !== controller) return;
          setBatch([...rows]);
        }
        return;
      }
      if (method === 'report') {
        const explanation = result.abstained ? null : overlay ?? await send('/explain', blob, 'gradcam');
        if (analysisRequest.current !== controller) return;
        exportReport(model.dataset_track, [{ ...result, ...explanation }]);
        return;
      }
      const response = await (method === 'predict' ? send('/predict', blob)
        : method === 'compare' ? send('/compare', blob)
          : method === 'segment' ? send('/segment', blob) : send('/explain', blob, method));
      if (analysisRequest.current !== controller) return;
      if (method === 'predict') setResult(withPresence(response, taskId));
      else if (method === 'compare') setComparison({
        ...response,
        models: Object.fromEntries(Object.entries(response.models).map(([id, value]) => [id, withPresence(value, taskId)])),
        ensemble: response.ensemble ? withPresence(response.ensemble, taskId) : null,
      });
      else if (method === 'segment') setSegmentation(response);
      else {
        setSegmentation(null);
        setOverlay(response);
      }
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
        <h2 id="analysis-title" ref={analysisHeading} tabIndex={-1}>MRI Analysis</h2>
        <p>Choose a task, then upload a de-identified scan or run a public sample.</p>
        <fieldset className="task-picker">
          <legend>What do you want to explore?</legend>
          {Object.entries(tasks).map(([id, item]) => <label key={id}>
            <input type="radio" name="analysis-task" value={id} checked={task === id} onChange={() => chooseTask(id)} />
            <span>{item.title}</span>
          </label>)}
        </fieldset>
        <p>{tasks[task].note}</p>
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
        {task !== 'segment' && <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" disabled={!chosen || pending === 'example'} value={chosen ? modelKey(chosen) : ''} onChange={(event) => {
            clearResult();
            setError('');
            setSelection(event.target.value);
          }}>
            {!chosen && <option value="">{modelError || (availableModels ? 'No checkpoints installed for this task' : 'Loading models…')}</option>}
            {supportedModels?.map((entry) => <option key={modelKey(entry)} value={modelKey(entry)}>
              {modelNames[entry.model_id]} · {entry.dataset_track === 'figshare' ? 'Figshare' : 'Kaggle'}
            </option>)}
            {availableModels && Object.entries(modelNames).filter(([id]) => !supportedModels.some(
              (entry) => entry.model_id === id
            )).map(([id, label]) => <option key={`missing/${id}`} disabled>
              {label} · checkpoint unavailable
            </option>)}
          </select>
          <button className="text-button model-refresh" type="button" disabled={loadingModels || Boolean(pending)}
            onClick={reloadModels}>{loadingModels ? 'Checking available models…' : 'Refresh available models'}</button>
          {modelError && availableModels && <p className="error" role="status">{modelError}</p>}
        </div>}
        {task !== 'segment' && chosen?.image_screen && <p>Image screening is active for this dataset.</p>}
        <div className="analysis-result">
          {task !== 'segment' && <><button className="text-button" type="button" disabled={scans.length !== 1 || !chosen || Boolean(pending)} onClick={() => void analyze('predict')}>
            {pending === 'predict' ? 'Analyzing…' : 'Run model'}
          </button>
          <button className="text-button" type="button" disabled={scans.length !== 1 || !chosen || Boolean(pending)} onClick={() => void analyze('compare')}>
            {pending === 'compare' ? 'Comparing…' : 'Compare models'}
          </button></>}
          {canSegment && <button className="text-button" type="button" disabled={scans.length !== 1 || !file || Boolean(pending)}
            aria-pressed={Boolean(segmentation)} onClick={() => segmentation ? setSegmentation(null) : void analyze('segment')}>
            {pending === 'segment' ? 'Generating U-Net mask…' : segmentation ? 'Hide U-Net mask' : 'Run U-Net segmentation'}
          </button>}
          {task === 'segment' && segmentationStatus && !canSegment && <p>U-Net checkpoint unavailable.</p>}
          {task === 'segment' && scans.length > 1 && <p>Choose one slice to run segmentation.</p>}
          {pending === 'example' && <p role="status">Loading the example…</p>}
          {segmentation && <p role="status">
            {segmentation.mask_present ? 'U-Net highlighted a region in this slice.' : 'U-Net returned an empty mask.'}
            {' '}This Figshare pilot estimates a region and can miss or misplace it.
          </p>}
          {task !== 'segment' && scans.length > 1 && <button className="text-button" type="button" disabled={!chosen || Boolean(pending)} onClick={() => { setBatch([]); void analyze('batch'); }}>
            {pending === 'batch' ? `Analyzing ${batch.length} of ${scans.length}…` : `Run batch of ${scans.length}`}
          </button>}
          {batch.length > 0 && (
            <div aria-live="polite">
              <ul>{batch.map((row, index) => <li key={index}><span>{row.name}</span><span>{row.error || (row.abstained ? 'Model abstained' : row.tumour_presence || `${className(row.predicted)} · ${percent(row.confidence)}`)}</span></li>)}</ul>
              <button type="button" className="text-button" disabled={Boolean(pending)} onClick={exportBatch}>Export predictions as CSV</button>
            </div>
          )}
          {result && (
            <div aria-live="polite">
              {result.abstained ? <p role="status">Model abstained. Its score was below the validation threshold.</p> : <>
                {result.tumour_presence && <p>Model prediction <strong>{result.tumour_presence}</strong></p>}
                <p>{result.tumour_presence ? 'Top class' : 'Model prediction'} <strong>{className(result.predicted)} · {percent(result.confidence)}</strong></p>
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
          {(image || scans.length > 0) && (
            <button className="icon-button" type="button" onClick={clearPreview} aria-label="Clear scan viewer">
              <X size={18} aria-hidden="true" />
            </button>
          )}
        </header>
        <div className="preview-body">
          {image ? (
            <>
              {segmentation ? <SegmentationViewer result={segmentation} outline={previewScan?.outline} />
                : <img className={sample && !overlaid ? 'grayscale' : undefined} src={image} alt={sample ? 'Illustrative axial brain scan' : overlay ? `Selected scan with ${explanationNames[overlay.method]} overlay` : 'Selected image preview'} />}
              <div className="preview-caption">
                <span aria-live="polite">{sample ? 'Illustration · no model output' : previewScan?.name}</span>
                {sample && (
                  <button className="overlay-button" type="button" aria-pressed={overlaid} onClick={() => setOverlaid(!overlaid)}>Show colour</button>
                )}
                {result && !result.abstained && Object.entries(explanationNames).map(([method, label]) => (
                  <button key={method} className="overlay-button" type="button" disabled={Boolean(pending)}
                    aria-pressed={!segmentation && overlay?.method === method}
                    onClick={() => {
                      if (overlay?.method === method) {
                        if (segmentation) setSegmentation(null);
                        else setOverlay(null);
                      } else void analyze(method);
                    }}>
                    {pending === method ? `Generating ${label}…` : `${!segmentation && overlay?.method === method ? 'Hide' : 'Show'} ${label}`}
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
      <ScanGallery onRun={runExample} />
      {comparison && (
        <section className="model-comparison" aria-label="Side-by-side model outputs">
          <h3>Same scan · {comparison.dataset_track === 'figshare' ? 'Figshare' : 'Kaggle'}</h3>
          <div className="lab-cards">
            {Object.entries(modelNames).map(([id, name]) => {
              const record = comparison.models[id];
              return <article key={id}>
                <h4>{name}</h4>
                {record?.abstained ? <p>Model abstained at the validation threshold.</p> : record ? <>
                  {record.tumour_presence && <p><strong>{record.tumour_presence}</strong></p>}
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
              {comparison.ensemble.tumour_presence && <p><strong>{comparison.ensemble.tumour_presence}</strong></p>}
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
    <div id="top" className="workspace-page">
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
