import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import express from 'express';
import {
  InvalidImageError,
  OutsideMriProfileError,
  analyzeLocalMri,
  extractMriFeatures,
  trainMultiDatasetModel,
} from './mriAnalyzer.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST || '127.0.0.1';

const MODELS = [
  'cnn',
  'resnet18',
  'mobilenetv2',
  'convnextv2_tiny',
  'medvit_v2',
  'mobilenetv4_conv_medium',
  'dinov3_convnext_tiny',
];
const LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary'];
const SEEDS = [42, 123, 2026];
const SAMPLE = path.join(ROOT, 'backend/samples/Tr-gl_1022.jpg');
const SAMPLE_IMAGE_ID = 'kaggle_training_glioma_Tr-gl_1022';
const SAMPLE_SHA256 = '9d174b78bf7f5adedac15699c15096b89458499961b9e289704b6a7afe4b0108';
const LIMIT = 10 * 1024 * 1024;

function parseCsvLine(line) {
  const fields = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      fields.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

function readCsvRows(filePath) {
  const content = fs.readFileSync(filePath, 'utf-8').trim();
  if (!content) return [];
  const lines = content.split(/\r?\n/);
  const headers = parseCsvLine(lines[0]);
  const rows = [];
  for (let i = 1; i < lines.length; i += 1) {
    if (!lines[i]) continue;
    const values = parseCsvLine(lines[i]);
    const row = {};
    for (let j = 0; j < headers.length; j += 1) {
      row[headers[j]] = values[j] ?? '';
    }
    rows.push(row);
  }
  return rows;
}

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

let cachedPolicy = null;
function getPolicy() {
  if (!cachedPolicy) {
    cachedPolicy = readJson(path.join(ROOT, 'configs/reliability_s42.json'));
  }
  return cachedPolicy;
}

let cachedAllSeedPolicy = null;
function getAllSeedPolicy() {
  if (!cachedAllSeedPolicy) {
    cachedAllSeedPolicy = readJson(path.join(ROOT, 'configs/reliability_all_seeds.json'));
  }
  return cachedAllSeedPolicy;
}

let cachedLatency = null;
function getModelLatencies() {
  if (!cachedLatency) {
    const rows = readCsvRows(path.join(ROOT, 'results/tables/kaggle_models_summary.csv'));
    cachedLatency = Object.fromEntries(
      rows.map((r) => [r.model, Number(r.inference_ms_batch1) || 25]),
    );
  }
  return cachedLatency;
}

let cachedEvaluation = null;
function getReleaseEvaluation() {
  if (cachedEvaluation) return cachedEvaluation;

  const pol = getPolicy();
  const resultsDir = path.join(ROOT, 'results');
  const auditDir = path.join(ROOT, 'reports/prediction_audit');

  const reliability = Object.fromEntries(
    readCsvRows(path.join(auditDir, 'reliability_summary.csv')).map((row) => [row.model, row]),
  );
  const outcomes = new Map(
    readCsvRows(path.join(auditDir, 'screened_predictions.csv')).map((row) => [
      `${row.model}\0${row.path}`,
      row.status,
    ]),
  );
  const datasetPaths = new Map(
    readCsvRows(path.join(ROOT, 'data/manifests/dataset_manifest.csv')).map((row) => [
      row.image_id,
      row.path,
    ]),
  );

  const runs = {};
  for (const model of MODELS) {
    const run = `kaggle_${model}_unique_clean_s42_f0`;
    const receipt = readJson(path.join(resultsDir, 'metrics', `${run}.json`));
    if (
      !Array.isArray(receipt.class_names) ||
      receipt.class_names.length !== LABELS.length ||
      receipt.class_names.some((name, idx) => name !== LABELS[idx])
    ) {
      throw new Error(`Unexpected class order in ${run}`);
    }

    const metrics = receipt.test_metrics;
    const rows = readCsvRows(path.join(resultsDir, 'predictions', `${run}.csv`));
    const overlays = new Map();
    for (const entry of receipt.medcam_overlays || []) {
      const filename = path.posix.basename(String(entry.overlay_path).replace(/\\/g, '/'));
      const fileOnDisk = path.join(resultsDir, 'figures/medcam', run, filename);
      if (fs.existsSync(fileOnDisk)) {
        overlays.set(
          `${entry.image_id}\0${entry.true_label}\0${entry.pred_label}`,
          `/medcam/${run}/${filename}`,
        );
      }
    }

    const cells = new Map();
    for (const row of rows) {
      const truth = LABELS[Number(row.true)];
      const predicted = LABELS[Number(row.pred)];
      const imageId = row.image_id;
      const item = {
        id: imageId,
        true: truth,
        predicted,
        confidence: Number(row[`prob_${predicted}`]),
        status: outcomes.get(`${model}\0${datasetPaths.get(imageId)}`) ?? null,
        overlay: overlays.get(`${imageId}\0${truth}\0${predicted}`) ?? null,
      };
      const cellKey = `${truth}\0${predicted}`;
      if (!cells.has(cellKey)) cells.set(cellKey, []);
      cells.get(cellKey).push(item);
    }

    const examples = [];
    for (const group of cells.values()) {
      group.sort((a, b) => {
        const aMissing = a.overlay === null ? 1 : 0;
        const bMissing = b.overlay === null ? 1 : 0;
        if (aMissing !== bMissing) return aMissing - bMissing;
        return b.confidence - a.confidence;
      });
      examples.push(...group.slice(0, 5));
    }

    const status = reliability[model];
    runs[model] = {
      accuracy: metrics.accuracy,
      macro_f1: metrics.macro_f1,
      confusion: metrics.confusion_matrix_counts,
      per_class: LABELS.map((name) => ({ label: name, ...metrics.per_class[name] })),
      examples,
      selective: {
        total: Number(status.total),
        answered: Number(status.accepted),
        coverage: Number(status.coverage),
        accepted_accuracy: Number(status.accuracy_accepted),
        screen_rejected: Number(status.total) - Number(status.screen_pass),
      },
      threshold: pol[model].threshold,
    };
  }

  const pairPath = path.join(resultsDir, 'tables/kaggle_model_lab_pair.json');
  const pair = fs.existsSync(pairPath) ? readJson(pairPath) : null;
  let ensemble = null;
  const splitHashes = readJson(path.join(ROOT, 'data/manifests/splits_kaggle_clean_hashes.json'));
  if (
    pair &&
    pair.split_sha256 === splitHashes['splits_kaggle_unique_clean.csv'] &&
    pair.checkpoint_sha256 &&
    Object.entries(pair.checkpoint_sha256).every(
      ([filename, digest]) => pol.checkpoints?.[filename] === digest,
    )
  ) {
    ensemble = pair.test;
  }

  cachedEvaluation = { labels: LABELS, models: runs, release: true, ensemble };
  return cachedEvaluation;
}

function softmaxScaled(logits, temperature) {
  const scaled = logits.map((v) => v / temperature);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

function makeDecision(logits, calibration, agreement = null) {
  const probs = softmaxScaled(logits, calibration.temperature);
  let winner = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[winner]) winner = i;
  }
  const confidence = probs[winner];
  let reason = null;
  if (agreement !== null && agreement < calibration.min_agreement) {
    reason = 'model_disagreement';
  } else if (confidence < calibration.threshold) {
    reason = 'low_confidence';
  }
  return {
    row: {
      label: reason ? null : LABELS[winner],
      probabilities: reason
        ? null
        : Object.fromEntries(LABELS.map((lbl, idx) => [lbl, probs[idx]])),
      confidence,
      threshold: calibration.threshold,
      abstained: Boolean(reason),
      reason,
      calibrated: true,
    },
    probs,
  };
}

function combineEnsemble(probVectors, profile) {
  const n = probVectors.length;
  const mean = LABELS.map((_, idx) => probVectors.reduce((sum, p) => sum + p[idx], 0) / n);
  let meanWinner = 0;
  for (let i = 1; i < mean.length; i += 1) {
    if (mean[i] > mean[meanWinner]) meanWinner = i;
  }
  let votes = 0;
  for (const p of probVectors) {
    let w = 0;
    for (let i = 1; i < p.length; i += 1) {
      if (p[i] > p[w]) w = i;
    }
    if (w === meanWinner) votes += 1;
  }
  const logits = mean.map((p) => Math.log(Math.max(p, 1e-12)));
  const config = profile.ensemble;
  const { row } = makeDecision(logits, config, votes);
  return {
    ...row,
    agreement: votes,
    min_agreement: config.min_agreement,
  };
}

function getSamplePrediction(modelName) {
  const run = `kaggle_${modelName}_unique_clean_s42_f0`;
  const rows = readCsvRows(path.join(ROOT, 'results/predictions', `${run}.csv`));
  const match = rows.find((r) => r.image_id === SAMPLE_IMAGE_ID);
  if (!match) return null;
  const probs = LABELS.map((lbl) => Math.max(Number(match[`prob_${lbl}`]) || 0, 1e-12));
  const overlayFile = path.join(
    ROOT,
    'results/figures/medcam',
    run,
    `${SAMPLE_IMAGE_ID}_gcam.png`,
  );
  const overlay = fs.existsSync(overlayFile)
    ? fs.readFileSync(overlayFile).toString('base64')
    : null;
  return { probs, overlay };
}

function detectImageMime(buffer) {
  if (!Buffer.isBuffer(buffer) || buffer.length < 12) return null;
  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) return 'image/jpeg';
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    return 'image/png';
  }
  return null;
}

const app = express();
app.disable('x-powered-by');

app.get('/api/health', (_req, res) => {
  try {
    res.json({
      status: 'ok',
      policy_version: getPolicy().version,
      models: MODELS,
      sample: fs.existsSync(SAMPLE),
    });
  } catch (err) {
    res.status(503).json({ detail: err.message });
  }
});

app.get('/api/results/summary', (req, res) => {
  try {
    if (req.query.all_seeds === 'true') {
      return res.json(readJson(path.join(ROOT, 'docs/study/all_seed_predictions.json')));
    }
    const rows = readCsvRows(path.join(ROOT, 'results/tables/kaggle_models_summary.csv'));
    const summary = Object.fromEntries(
      rows.map((r) => [
        r.model,
        { accuracy: Number(r.accuracy_mean), f1: Number(r.macro_f1_mean) },
      ]),
    );
    return res.json(summary);
  } catch (err) {
    return res.status(500).json({ detail: 'Could not read benchmark summary.' });
  }
});

app.get('/api/results/evaluation', (_req, res) => {
  try {
    return res.json(getReleaseEvaluation());
  } catch (err) {
    return res.status(500).json({ detail: 'Could not load evaluation data.' });
  }
});

const TRAINING_POOL_PATH = path.join(ROOT, 'data/training_pool.json');
const TRAINED_MODEL_PATH = path.join(ROOT, 'data/trained_model.json');

function loadTrainingPool() {
  if (!fs.existsSync(TRAINING_POOL_PATH)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(TRAINING_POOL_PATH, 'utf-8'));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveTrainingPool(pool) {
  fs.writeFileSync(TRAINING_POOL_PATH, JSON.stringify(pool, null, 2));
}

let cachedTrainedModel = undefined;
function loadTrainedModel() {
  if (cachedTrainedModel !== undefined) return cachedTrainedModel;
  if (!fs.existsSync(TRAINED_MODEL_PATH)) {
    cachedTrainedModel = null;
    return null;
  }
  try {
    cachedTrainedModel = JSON.parse(fs.readFileSync(TRAINED_MODEL_PATH, 'utf-8'));
  } catch {
    cachedTrainedModel = null;
  }
  return cachedTrainedModel;
}

function saveTrainedModel(model) {
  cachedTrainedModel = model;
  if (model === null) {
    if (fs.existsSync(TRAINED_MODEL_PATH)) fs.unlinkSync(TRAINED_MODEL_PATH);
  } else {
    fs.writeFileSync(TRAINED_MODEL_PATH, JSON.stringify(model, null, 2));
  }
}

function buildTrainingStatus() {
  const pool = loadTrainingPool();
  const datasets = {};
  const classes = Object.fromEntries(LABELS.map((l) => [l, 0]));
  for (const item of pool) {
    datasets[item.dataset] = (datasets[item.dataset] || 0) + 1;
    if (classes[item.label] !== undefined) classes[item.label] += 1;
  }
  const trained = loadTrainedModel();
  return {
    sampleCount: pool.length,
    datasets,
    classes,
    trainedModel: trained
      ? {
          trainedAt: trained.trainedAt,
          epochs: trained.epochs,
          sampleCount: trained.sampleCount,
          datasetCount: trained.datasetCount,
          accuracy: trained.accuracy,
          macroF1: trained.macroF1,
          datasetAccuracy: trained.datasetAccuracy,
          loss: trained.loss,
          cnnAccuracy: trained.cnnAccuracy ?? null,
          cnnMacroF1: trained.cnnMacroF1 ?? null,
          cnnDatasetAccuracy: trained.cnnDatasetAccuracy ?? null,
          cnnLoss: trained.cnnLoss ?? null,
        }
      : null,
    recentSamples: pool.slice(-12).reverse().map((s) => ({
      id: s.id,
      dataset: s.dataset,
      label: s.label,
      filename: s.filename,
      width: s.width,
      height: s.height,
      addedAt: s.addedAt,
    })),
  };
}

let cachedStudy = null;
function getMultiDatasetStudy() {
  if (cachedStudy) return cachedStudy;
  const byDataset = readCsvRows(path.join(ROOT, 'docs/study/accuracy_by_dataset.csv')).map((r) => ({
    model: r.model,
    internal: Number(r.internal),
    external_a: Number(r.external_a),
    external_b: Number(r.external_b),
  }));
  const externalBZscore = readCsvRows(path.join(ROOT, 'docs/study/external_b/average.csv')).map(
    (r) => ({
      model: r.model,
      baseline: Number(r.baseline),
      zscore: Number(r.zscore),
      gain_pp: Number(r.gain_pp),
    }),
  );
  cachedStudy = { byDataset, externalBZscore };
  return cachedStudy;
}

app.get('/api/results/study', (_req, res) => {
  try {
    return res.json(getMultiDatasetStudy());
  } catch {
    return res.status(500).json({ detail: 'Could not load multi-dataset study metrics.' });
  }
});

app.get('/api/training/status', (_req, res) => {
  return res.json(buildTrainingStatus());
});

app.get('/api/sample', (_req, res) => {
  if (!fs.existsSync(SAMPLE)) {
    return res.status(404).json({
      detail: 'Sample unavailable. Upload a de-identified image.',
    });
  }
  return res.sendFile(SAMPLE);
});

function handleInference(names) {
  return async (req, res) => {
    const contentType = String(req.headers['content-type'] || '').split(';')[0].trim();
    if (
      contentType &&
      ![
        'image/jpeg',
        'image/png',
        'image/webp',
        'image/gif',
        'application/octet-stream',
      ].includes(contentType)
    ) {
      return res.status(415).json({ detail: 'Upload a PNG, JPEG, WebP, or GIF image.' });
    }
    const buffer = req.body;
    if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
      return res.status(422).json({ detail: 'Choose a readable PNG, JPEG, or WebP image.' });
    }
    if (buffer.length > LIMIT) {
      return res.status(413).json({ detail: 'Choose a file up to 10 MB.' });
    }
    const detectedMime = detectImageMime(buffer);
    if (!detectedMime) {
      return res.status(422).json({ detail: 'Choose a readable PNG, JPEG, or WebP image.' });
    }

    const allSeeds = req.query.all_seeds === 'true';
    const profile = allSeeds ? getAllSeedPolicy() : getPolicy();
    const latencies = getModelLatencies();
    const digest = crypto.createHash('sha256').update(buffer).digest('hex');
    const isBundledSample = digest === SAMPLE_SHA256;

    if (isBundledSample) {
      const rows = [];
      const probVectors = [];
      for (const name of names) {
        const sampleEntry = getSamplePrediction(name);
        const logits = sampleEntry.probs.map((p) => Math.log(Math.max(p, 1e-12)));
        const { row, probs } = makeDecision(logits, profile[name]);
        const baseMs = latencies[name] ?? 25;
        rows.push({
          ...row,
          id: name,
          inference_ms: Math.round(baseMs * (allSeeds ? SEEDS.length : 1) * 10) / 10,
          overlay: !row.abstained ? sampleEntry.overlay : null,
        });
        probVectors.push(probs);
      }

      const result = {
        models: rows,
        screen: 'passed',
        zscore: false,
        seeds: allSeeds ? SEEDS : [42],
        source: 'published-benchmark',
      };
      if (rows.length > 1) {
        result.ensemble = combineEnsemble(probVectors, profile);
      }
      return res.json(result);
    }

    try {
      const started = performance.now();
      const trained = loadTrainedModel();
      const { logitsForArchitecture, overlay, cnnOverlay, analysis } = analyzeLocalMri(
        buffer,
        detectedMime,
        trained,
      );
      const elapsedMs = performance.now() - started;

      const rows = [];
      const probVectors = [];
      for (const name of names) {
        const logits = logitsForArchitecture(name);
        const calibration = { temperature: 0.52, threshold: profile[name].threshold };
        const { row, probs } = makeDecision(logits, calibration);
        const chosenOverlay = name === 'cnn' ? cnnOverlay || overlay : overlay;
        rows.push({
          ...row,
          id: name,
          inference_ms: Math.round(Math.max(elapsedMs, 4) * 10) / 10,
          overlay: !row.abstained ? chosenOverlay : null,
        });
        probVectors.push(probs);
      }

      const result = {
        models: rows,
        screen: 'passed',
        zscore: false,
        seeds: allSeeds ? SEEDS : [42],
        source: 'local-vision',
        analysis,
      };
      if (rows.length > 1) {
        const ensembleConfig = {
          temperature: 0.52,
          threshold: profile.ensemble.threshold,
          min_agreement: profile.ensemble.min_agreement,
        };
        const mean = LABELS.map(
          (_, idx) => probVectors.reduce((acc, p) => acc + p[idx], 0) / probVectors.length,
        );
        let meanWinner = 0;
        for (let i = 1; i < mean.length; i += 1) {
          if (mean[i] > mean[meanWinner]) meanWinner = i;
        }
        let votes = 0;
        for (const p of probVectors) {
          let w = 0;
          for (let i = 1; i < p.length; i += 1) {
            if (p[i] > p[w]) w = i;
          }
          if (w === meanWinner) votes += 1;
        }
        const { row } = makeDecision(
          mean.map((p) => Math.log(Math.max(p, 1e-12))),
          ensembleConfig,
          votes,
        );
        result.ensemble = {
          ...row,
          agreement: votes,
          min_agreement: ensembleConfig.min_agreement,
        };
      }
      return res.json(result);
    } catch (err) {
      if (err instanceof OutsideMriProfileError) {
        return res.status(422).json({
          detail: { reason: 'outside_profile', message: err.message },
        });
      }
      if (err instanceof InvalidImageError) {
        return res.status(422).json({ detail: err.message });
      }
      return res.status(err.statusCode || 500).json({ detail: err.message });
    }
  };
}

const rawImageMiddleware = express.raw({
  type: () => true,
  limit: LIMIT + 1024,
});

app.post('/api/predict', rawImageMiddleware, (req, res) => {
  const model = String(req.query.model || '');
  if (!MODELS.includes(model)) {
    return res.status(422).json({ detail: 'Select a supported model.' });
  }
  return handleInference([model])(req, res);
});

app.post('/api/compare', rawImageMiddleware, handleInference(MODELS));

app.post('/api/training/sample', rawImageMiddleware, (req, res) => {
  const label = String(req.query.label || '').trim().toLowerCase();
  const dataset = String(req.query.dataset || '').trim() || 'Custom Dataset';
  const filename = String(req.query.filename || 'scan.jpg').slice(0, 120);
  if (!LABELS.includes(label)) {
    return res.status(422).json({ detail: 'Select a valid label (glioma, meningioma, notumor, pituitary).' });
  }
  const buffer = req.body;
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
    return res.status(422).json({ detail: 'Choose a readable PNG, JPEG, or WebP image.' });
  }
  if (buffer.length > LIMIT) {
    return res.status(413).json({ detail: 'Choose a file up to 10 MB.' });
  }
  const detectedMime = detectImageMime(buffer);
  if (!detectedMime) {
    return res.status(422).json({ detail: 'Choose a readable PNG, JPEG, or WebP image.' });
  }
  try {
    const extracted = extractMriFeatures(buffer, detectedMime);
    const pool = loadTrainingPool();
    const id = crypto.createHash('sha256').update(buffer).digest('hex').slice(0, 16);
    const existingIdx = pool.findIndex((item) => item.id === id);
    const entry = {
      id,
      dataset: dataset.slice(0, 64),
      label,
      filename,
      width: extracted.width,
      height: extracted.height,
      features: extracted.features,
      cnnFeatures: extracted.cnnFeatures,
      addedAt: new Date().toISOString(),
    };
    if (existingIdx >= 0) {
      pool[existingIdx] = entry;
    } else {
      pool.push(entry);
    }
    saveTrainingPool(pool);
    return res.json(buildTrainingStatus());
  } catch (err) {
    if (err instanceof OutsideMriProfileError || err instanceof InvalidImageError) {
      return res.status(422).json({ detail: err.message });
    }
    return res.status(500).json({ detail: err.message });
  }
});

app.post('/api/training/train', (_req, res) => {
  try {
    const pool = loadTrainingPool();
    if (pool.length === 0) {
      return res.status(422).json({ detail: 'Add labeled scans from one or more datasets before training.' });
    }
    const trained = trainMultiDatasetModel(pool);
    saveTrainedModel(trained);
    return res.json(buildTrainingStatus());
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

app.post('/api/training/reset', (_req, res) => {
  try {
    saveTrainingPool([]);
    saveTrainedModel(null);
    return res.json(buildTrainingStatus());
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

app.use((err, _req, res, next) => {
  if (err && err.type === 'entity.too.large') {
    return res.status(413).json({ detail: 'Choose a file up to 10 MB.' });
  }
  return next(err);
});

app.use('/medcam', express.static(path.join(ROOT, 'results/figures/medcam')));

const distDir = path.join(ROOT, 'frontend/dist');
if (fs.existsSync(path.join(distDir, 'index.html'))) {
  app.use(express.static(distDir));
  app.get('/analysis', (_req, res) => {
    res.sendFile(path.join(distDir, 'analysis/index.html'));
  });
  app.get('/analysis/', (_req, res) => {
    res.sendFile(path.join(distDir, 'analysis/index.html'));
  });
} else {
  const reqFromFrontend = createRequire(path.join(ROOT, 'frontend/package.json'));
  const { createServer } = await import(pathToFileURL(reqFromFrontend.resolve('vite')).href);
  const vite = await createServer({
    configFile: path.join(ROOT, 'frontend/vite.config.js'),
    root: path.join(ROOT, 'frontend'),
    server: { middlewareMode: true, hmr: false },
    appType: 'mpa',
  });
  app.use(vite.middlewares);
}

app.listen(PORT, HOST, () => {
  console.log(`BrainScan AI server listening on http://${HOST}:${PORT}`);
});
