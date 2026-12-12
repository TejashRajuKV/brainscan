import { percent } from './researchApi.js';

const labels = { cnn: 'Custom CNN', resnet18: 'ResNet18', mobilenetv2: 'MobileNetV2', ensemble: 'Three-model average' };
const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));
const classLabel = (value) => value === 'notumor' ? 'No tumour' : value;

export function predictionReport(dataset, records) {
  const sections = records.map((record) => {
    const rows = record.abstained ? '' : record.classes.map((label, index) =>
      '<tr><th scope="row">' + escapeHtml(classLabel(label)) + '</th><td>'
      + percent(record.probabilities[index]) + '</td></tr>').join('');
    const overlay = String(record.overlay_png_base64 ?? '');
    const overlayLabel = record.method === 'occlusion' ? 'Occlusion overlay' : 'Grad-CAM overlay';
    const figure = !record.abstained && /^[A-Za-z0-9+/]+={0,2}$/.test(overlay)
      ? `<figure><img alt="${overlayLabel}" src="data:image/png;base64,${overlay}"><figcaption>${overlayLabel}</figcaption></figure>`
      : '';
    const status = record.abstained ? 'Abstained at the validation threshold.'
      : escapeHtml(classLabel(record.predicted)) + ' · ' + percent(record.confidence);
    const scoreType = record.calibrated ? 'Temperature-scaled on validation slices.'
      : record.model_id === 'ensemble' ? 'Equal-weight average of three model outputs.'
        : 'Uncalibrated model scores.';
    const presence = record.tumour_presence ? '<p><strong>' + escapeHtml(record.tumour_presence) + '</strong></p>' : '';
    return '<section><h2>' + escapeHtml(labels[record.model_id]) + '</h2>' + presence + '<p>' + status + '</p><p>' + scoreType
      + '</p>' + (rows ? '<table>' + rows + '</table>' : '') + figure + '</section>';
  }).join('');
  return '<!doctype html><html lang="en"><meta charset="utf-8">'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">'
    + '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'">'
    + '<title>BrainScan AI research report</title><style>'
    + 'body{font:16px system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#1a242c}'
    + 'section{border-top:1px solid #aeb8bd;padding:1rem 0;break-inside:avoid}'
    + 'figure{margin:1rem 0}img{display:block;width:min(100%,22rem);height:auto}'
    + 'th,td{text-align:left;padding:.2rem 1rem .2rem 0}</style>'
    + '<h1>BrainScan AI research report</h1><p><strong>Research prototype · not for clinical use.</strong></p>'
    + '<p>Dataset track · ' + (dataset === 'figshare' ? 'Figshare' : 'Kaggle') + '</p>'
    + '<p>Scores can be unreliable on unfamiliar images. Attribution overlays can highlight background or scan artefacts.</p>'
    + sections + '</html>';
}

export function downloadFile(contents, type, filename) {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
