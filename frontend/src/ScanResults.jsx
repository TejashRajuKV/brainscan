import React from 'react';

const labels = { glioma: 'Glioma', meningioma: 'Meningioma', notumor: 'No tumour', pituitary: 'Pituitary' };
function pct(x) {
  if (x >= 0.999) return '≥99.9%';
  if (x < 0.001) return '<0.1%';
  return (x * 100).toFixed(1) + '%';
}

function Distribution({ result }) {
  if (result.abstained) {
    return <p role="status" className="withheld">
      {result.reason === 'model_disagreement'
        ? 'The ensemble requires at least ' + result.min_agreement + ' models to agree.'
        : 'Top score ' + pct(result.confidence) + ' falls below the ' + pct(result.threshold) + ' cutoff.'}
    </p>;
  }
  return <div className="distribution">
    {Object.entries(result.probabilities).map(([key, value]) =>
      <div key={key} className={result.label === key ? 'leading' : ''}>
        <span>{labels[key]}</span><meter aria-label={labels[key]} min="0" max="1" value={value} />
        <span>{pct(value)}</span>
      </div>)}
  </div>;
}

export default function ScanResults({ results, selected, select, names }) {
  const { ensemble, models, analysis, source } = results;
  const current = models.find(row => row.id === selected) || models[0];
  return <section className="scan-results" aria-label="Inference results">
    {source === 'local-vision' && analysis ? (
      <p className="score-warning">
        <strong>Local MRI Screening · {analysis.modality_summary}</strong> — {analysis.visual_findings} (Research prototype only; not for clinical diagnosis.)
      </p>
    ) : (
      <p className="score-warning"><strong>Average of seeds {results.seeds.join(' · ')}</strong> · For research only. Image screening cannot verify that the upload is an MRI. Scores may be overconfident on other datasets.</p>
    )}
    {ensemble && <div className="mean-result">
      <div><p className="eyebrow">Calibrated ensemble</p><h2>{ensemble.abstained ? 'Prediction withheld' : labels[ensemble.label]}</h2>
        <p>{ensemble.agreement} of {models.length} models agreed on the top class before individual cutoffs.</p></div>
      <Distribution result={ensemble} />
    </div>}
    <div className={ensemble ? 'result-grid' : undefined}>
      {ensemble && <div>
        <h3>Compare models</h3>
        {models.map(row => <button type="button" key={row.id} className="result-row"
          aria-pressed={row.id === current.id} onClick={() => select(row.id)}>
          <span>{names[row.id]}<small>{row.inference_ms} ms · CPU</small></span>
          <span>{row.abstained ? 'Withheld' : labels[row.label]}</span><strong>{row.abstained ? '—' : pct(row.confidence)}</strong>
        </button>)}
      </div>}
      <div className={ensemble ? undefined : 'result-grid'}>
        <div>
          <p className="eyebrow">{names[current.id]}</p>
          <h2>{current.abstained ? 'Prediction withheld' : labels[current.label]}</h2>
          {!ensemble && <p>{current.inference_ms} ms · CPU forward pass</p>}
        </div>
        <Distribution result={current} />
      </div>
    </div>
  </section>;
}
