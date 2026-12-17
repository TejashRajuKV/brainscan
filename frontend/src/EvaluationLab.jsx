import React, { useEffect, useState } from 'react';
import './evaluation.css';

const base = '/evaluation/';
const classNames = { glioma: 'Glioma', meningioma: 'Meningioma', notumor: 'No tumour', pituitary: 'Pituitary' };
const labelName = (label) => classNames[label] ?? label;
const percent = (value) => value == null ? '—' : `${(100 * value).toFixed(1)}%`;

function useReport(url) {
  const [state, setState] = useState({ loading: true });
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch(url, { signal: controller.signal, cache: 'no-store' });
        const type = response.headers.get('content-type') ?? '';
        if (response.status === 404 || (response.ok && type.includes('text/html'))) {
          setState({ loading: false });
        } else {
          if (!response.ok) throw new Error('Report request failed');
          const data = await response.json();
          if (!controller.signal.aborted) setState({ data, loading: false });
        }
      } catch {
        if (!controller.signal.aborted) setState({ loading: false, error: true });
      }
    }
    void load();
    return () => controller.abort();
  }, [url]);
  return state;
}

function Coverage({ evidence }) {
  return <p>{evidence.answered} of {evidence.total} answered ({percent(evidence.coverage)} coverage).
    {' '}Accuracy among answered cases {percent(evidence.accepted_accuracy)}.</p>;
}

function ErrorExplorer({ evidence, labels, modelNames, release }) {
  const names = Object.keys(evidence);
  const [name, setName] = useState(names[0]);
  const [cell, setCell] = useState(null);
  const run = evidence[name];
  const selected = cell && run.examples.filter((row) => row.true === cell.truth && row.predicted === cell.prediction);
  const total = run.per_class.reduce((sum, row) => sum + row.support, 0);
  return (
    <section className="error-explorer" aria-labelledby="error-explorer-title">
      <header className="explorer-header">
        <div>
          <h3 id="error-explorer-title">Classification error explorer</h3>
          <p>See how the model performs on each class and where it makes mistakes.</p>
        </div>
        <div className="explorer-model">
          <label htmlFor="evaluation-model">Evaluation model</label>
          <select id="evaluation-model" value={name} onChange={(event) => { setName(event.target.value); setCell(null); }}>
            {names.map((model) => <option key={model} value={model}>{modelNames[model] ?? model}</option>)}
          </select>
        </div>
      </header>

      <dl className="explorer-stats">
        <div><dt>Accuracy</dt><dd>{percent(run.accuracy)}</dd></div>
        <div><dt>Macro-F1</dt><dd>{percent(run.macro_f1)}</dd></div>
        <div><dt>Test images</dt><dd>{total.toLocaleString()}</dd></div>
      </dl>

      <div className="explorer-tables">
        <div className="explorer-panel">
          <div className="explorer-panel-header">
            <h4 id="class-performance-title">Per-class performance</h4>
            <p>Precision, recall and F1 for each recorded class.</p>
          </div>
          <div className="evaluation-table" tabIndex={0} role="region" aria-labelledby="class-performance-title">
            <table className="class-performance" aria-labelledby="class-performance-title">
              <thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Cases</th></tr></thead>
              <tbody>{run.per_class.map((row) => (
                <tr key={row.label}>
                  <th scope="row">{labelName(row.label)}</th><td>{percent(row.precision)}</td>
                  <td>{percent(row.recall)}</td><td className="class-f1">{percent(row.f1)}</td><td>{row.support}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </div>

        <div className="explorer-panel">
          <div className="explorer-panel-header">
            <h4 id="confusion-title">Confusion matrix</h4>
            <p>Rows are recorded labels. Columns are predictions. Select a count to see cases.</p>
          </div>
          <div className="matrix-legend">
            <span><i className="matrix-key matrix-match" aria-hidden="true" /> Correct</span>
            <span><i className="matrix-key matrix-error" aria-hidden="true" /> Misclassified</span>
          </div>
          <div className="evaluation-table" tabIndex={0} role="region" aria-labelledby="confusion-title">
            <table className="confusion-matrix" aria-labelledby="confusion-title">
              <thead><tr><th scope="col">Recorded label</th>{labels.map((label) => <th scope="col" key={label}>{labelName(label)}</th>)}</tr></thead>
              <tbody>{run.confusion.map((row, i) => {
                const rowTotal = row.reduce((sum, count) => sum + count, 0);
                return <tr key={labels[i]}><th scope="row">{labelName(labels[i])}</th>
                  {row.map((count, j) => <td key={labels[j]}>{count ? (
                    <button className={i === j ? 'matrix-match' : 'matrix-error'}
                      style={{ '--matrix-fill': percent(0.13 + 0.54 * count / rowTotal) }}
                      type="button" aria-pressed={cell?.truth === labels[i] && cell?.prediction === labels[j]}
                      aria-label={`${count} cases: ${labelName(labels[i])} predicted as ${labelName(labels[j])}`}
                      onClick={() => setCell({ truth: labels[i], prediction: labels[j] })}>{count}</button>
                  ) : <span className="matrix-empty">0</span>}</td>)}
                </tr>;
              })}</tbody>
            </table>
          </div>
        </div>
      </div>

      {release && <p className="explorer-footnote">Counts use the original benchmark predictions, before image screening and low-confidence withholding.</p>}
      {selected && <section className="explorer-cases" aria-labelledby="selected-cases-title" aria-live="polite">
        <div className="explorer-case-heading">
          <h4 id="selected-cases-title">{labelName(cell.truth)} predicted as {labelName(cell.prediction)}</h4>
          <span>{selected.length} {selected.length === 1 ? 'example' : 'examples'}</span>
        </div>
        {selected.length === 0 && <p>Example images are unavailable for this group.</p>}
        <div className="lab-cards">{selected.map((row) => <article key={row.id}>
          <h5>{row.id}</h5>
          <p>{(row.unsure || row.status === 'low_confidence') ? 'Prediction withheld · ' : ''}
            {row.status === 'outside_profile' ? 'Image screened out · ' : ''}
            {release ? 'Original benchmark score' : 'Confidence'} {percent(row.confidence)}</p>
          {row.overlay ? <img loading="lazy" src={row.overlay.startsWith('/') ? row.overlay : base + row.overlay} alt="MedCAM overlay for this test case" /> : <p>MedCAM overlay unavailable for this case.</p>}
        </article>)}</div>
      </section>}
    </section>
  );
}

function ChallengeSet({ evidence }) {
  if (!evidence) return <p>External evaluation is awaiting a sourced case manifest and model predictions.</p>;
  const cohorts = { real_mri: 'Labelled real MRI', synthetic: 'Synthetic MRI stress tests', unsuitable: 'Unsuitable input stress tests' };
  return <>
    <p>Model: {evidence.model}. Cases with detected image matches are excluded from scoring. A clean image audit does not establish patient independence.</p>
    {evidence.real && <Coverage evidence={evidence.real} />}
    {Object.entries(cohorts).map(([kind, title]) => <div key={kind}>
      <h4>{title}</h4>
      <ul>{evidence.cases.filter((row) => row.kind === kind).map((row) => (
        <li key={row.id}>
          <strong>{row.id}</strong> · {row.source}
          {row.label && ` · Recorded label: ${labelName(row.label)} (${row.label_evidence})`}
          {row.exclusion ? ` · Excluded: ${row.exclusion}`
            : ` · ${row.unsure ? 'Unsure' : labelName(row.predicted)} · ${percent(row.confidence)} top score`}
        </li>
      ))}</ul>
    </div>)}
  </>;
}

export default function EvaluationLab({ names }) {
  const evaluation = useReport(base + 'evaluation.json');
  const release = useReport('/api/results/evaluation');
  const data = release.data ?? evaluation.data;
  return <div className="evaluation-lab">
    {data && Object.keys(data.models).length ? <ErrorExplorer key={data.release ? "release" : "local"} evidence={data.models} labels={data.labels} modelNames={names} release={data.release} />
      : <p role="status">{evaluation.loading || release.loading ? 'Checking for verified evaluation results…'
        : evaluation.error || release.error ? 'The evaluation report could not be read.'
          : 'The error explorer is awaiting completed checkpoints.'}</p>}
    {evaluation.data?.external && <section aria-labelledby="challenge-title">
      <h3 id="challenge-title">External scan challenge set</h3>
      <ChallengeSet evidence={evaluation.data.external} />
    </section>}
  </div>;
}
