"""Local research workspace. Run from the project root with python -m uvicorn backend.app:app."""
import csv
import json
import logging
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.model_lab import release_evaluation
from backend.inference import MODELS, analyze
from backend.reliability import OutsideProfile, policy

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'backend/samples/Tr-gl_1022.jpg'
LIMIT = 10 * 1024 * 1024
torch.set_num_threads(min(4, torch.get_num_threads()))
app = FastAPI(title='MRI research workspace')


@app.get('/api/health')
def health():
    return {'status': 'ok', 'policy_version': policy()['version'], 'models': MODELS, 'sample': SAMPLE.is_file()}


@app.get('/api/results/summary')
def summary(all_seeds: bool = False):
    if all_seeds:
        return json.loads((ROOT / 'docs/study/all_seed_predictions.json').read_text())
    with (ROOT / 'results/tables/kaggle_models_summary.csv').open() as f:
        return {r['model']: {'accuracy': float(r['accuracy_mean']), 'f1': float(r['macro_f1_mean'])}
                for r in csv.DictReader(f)}


@app.get('/api/results/evaluation')
def evaluation():
    return release_evaluation(ROOT, MODELS, policy())


@app.get('/api/sample')
def sample():
    if not SAMPLE.is_file():
        raise HTTPException(404, 'Sample unavailable. Upload a de-identified image.')
    return FileResponse(SAMPLE)


async def run(request, names, zscore, all_seeds):
    if request.headers.get('content-type', '').split(';')[0] not in ('image/jpeg', 'image/png'):
        raise HTTPException(415, 'Upload a PNG or JPEG.')
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > LIMIT:
            raise HTTPException(413, 'Choose a file up to 10 MB.')
        data.extend(chunk)
    try:
        return await run_in_threadpool(analyze, data, names, zscore=zscore, all_seeds=all_seeds)
    except OutsideProfile as exc:
        raise HTTPException(422, detail={'reason': 'outside_profile', 'message': str(exc)}) from exc
    except ValueError as exc:
        if 'checksum' in str(exc).lower() or 'SHA-256' in str(exc) or 'checkpoint' in str(exc):
            raise HTTPException(503, 'Verify the model files with python verify_models.py --all-seeds.') from exc
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, 'Missing model files. Install the verified seed 123 and 2026 weights in checkpoints/.') from exc
    except (RuntimeError, OSError) as exc:
        logging.exception('Inference failed')
        raise HTTPException(503, 'Check the server and checkpoint downloads, then retry.') from exc


@app.post('/api/predict')
async def single(request: Request, model: str, zscore: bool = False, all_seeds: bool = False):
    if model not in MODELS:
        raise HTTPException(422, 'Select a supported model.')
    return await run(request, [model], zscore, all_seeds)


@app.post('/api/compare')
async def compare(request: Request, zscore: bool = False, all_seeds: bool = False):
    return await run(request, MODELS, zscore, all_seeds)


app.mount('/medcam', StaticFiles(directory=ROOT / 'results/figures/medcam'), name='medcam')

dist = ROOT / 'frontend/dist'
if dist.is_dir():
    app.mount('/', StaticFiles(directory=dist, html=True))
