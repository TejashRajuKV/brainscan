"""BrainScan research API. Start with python -m uvicorn backend.app:app."""

import csv
import json
import os
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

import torch
from fastapi import APIRouter, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from backend.inference import (
    DISCLAIMER, MAX_BYTES, MODEL_IDS, Checkpoint, ModelRegistry, decode_image, ensemble_prediction, explain, predict,
)

ROOT = Path(__file__).resolve().parents[1]
Dataset = Literal["figshare", "kaggle"]
Model = Literal["cnn", "resnet18", "mobilenetv2"]


def table(filename: str) -> list[dict]:
    path = ROOT / "results" / "tables" / filename
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@asynccontextmanager
async def lifespan(app: FastAPI):
    directory = Path(os.environ.get("BRAINSCAN_CHECKPOINTS", ROOT / "checkpoints" / "demo"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        registry = ModelRegistry(directory, device, ROOT / "results" / "tables")
    except torch.cuda.OutOfMemoryError:
        registry = ModelRegistry(directory, torch.device("cpu"), ROOT / "results" / "tables")
    app.state.registry = registry
    yield


app = FastAPI(title="BrainScan AI", description=DISCLAIMER, lifespan=lifespan)
api = APIRouter()


@api.get("/health")
def health():
    return {"status": "ok"}


@api.get("/models")
def models(request: Request):
    registry = request.app.state.registry
    registry.refresh()
    return [
        {"model_id": model, "dataset_track": track, "calibrated": entry.temperature is not None,
         "image_screen": track in registry.screens}
        for (track, model), entry in registry.models.copy().items()
    ]


def image_input(file: UploadFile) -> bytes:
    try:
        data = file.file.read(MAX_BYTES + 1)
    finally:
        file.file.close()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Choose an image up to 10 MB.")
    return data


def checked_image(data: bytes, registry: ModelRegistry, entry: Checkpoint, dataset: str):
    try:
        image = decode_image(data, dataset, entry.payload["config"]["preprocessing"])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Choose a readable PNG or JPEG image.") from error
    screen = registry.screens.get(dataset)
    if screen is not None and screen.rejects(image[0].numpy()):
        raise HTTPException(422, "The image falls outside the reference scan profile for this dataset.")
    return image


def registered_model(request: Request, dataset: str, model: str):
    registry = request.app.state.registry
    if (dataset, model) not in registry.models:
        registry.refresh()
    entry = registry.models.get((dataset, model))
    if entry is None:
        raise HTTPException(404, "No checkpoint is available for this model and dataset.")
    return registry, entry


@api.post("/predict")
def predict_image(request: Request, file: UploadFile, model_id: Model = Form(), dataset_track: Dataset = Form()):
    registry, entry = registered_model(request, dataset_track, model_id)
    image = checked_image(image_input(file), registry, entry, dataset_track)
    with registry.lock:
        return predict(entry, image)


@api.post("/explain")
def explain_image(
    request: Request, file: UploadFile, model_id: Model = Form(),
    dataset_track: Dataset = Form(), method: Literal["gradcam", "occlusion"] = Form("gradcam"),
):
    registry, entry = registered_model(request, dataset_track, model_id)
    image = checked_image(image_input(file), registry, entry, dataset_track)
    with registry.lock:
        if entry.threshold is not None and predict(entry, image)["abstained"]:
            raise HTTPException(422, "The model abstained because its score was below the validation threshold.")
        return {"overlay_png_base64": explain(entry, image, method), "method": method, "disclaimer": DISCLAIMER}


@api.post("/compare")
def compare_image(request: Request, file: UploadFile, dataset_track: Dataset = Form()):
    registry = request.app.state.registry
    registry.refresh()
    entries = {model: registry.models[dataset_track, model] for model in MODEL_IDS
               if (dataset_track, model) in registry.models}
    if not entries:
        raise HTTPException(404, "No checkpoints are available for this dataset.")
    data = image_input(file)
    # Check each preprocessing profile once before any inference.
    profiles = {}
    images = {}
    for model, entry in entries.items():
        preprocessing = entry.payload["config"]["preprocessing"]
        key = (preprocessing["image_size"], preprocessing.get("figshare_percentile"))
        if key not in profiles:
            profiles[key] = checked_image(data, registry, entry, dataset_track)
        images[model] = profiles[key]
    results = {}
    with registry.lock:
        for model, entry in entries.items():
            image = images[model]
            prediction = predict(entry, image)
            prediction["overlay_png_base64"] = None if prediction["abstained"] else explain(entry, image, "gradcam")
            results[model] = prediction
    return {
        "models": results, "missing_models": [model for model in MODEL_IDS if model not in results],
        "ensemble": ensemble_prediction(results, dataset_track),
        "dataset_track": dataset_track,
    }


@api.get("/results/summary")
def results_summary():
    rows = table("transfer_per_run.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["model"]].append(row)
    summary = []
    for (dataset, model), runs in sorted(groups.items()):
        entry = {"dataset": dataset, "model": model, "runs": len(runs)}
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "ece_15"):
            values = [float(row[metric]) for row in runs if row[metric]]
            entry[metric] = mean(values) if values else None
            entry[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        entry["confusion_figure"] = f"/figures/confusion_{dataset}_{model}.png"
        summary.append(entry)

    matched = defaultdict(list)
    for row in table("benchmark_ensemble_per_run.csv"):
        matched[row["dataset"]].append(row)
    for dataset, runs in matched.items():
        entry = {"dataset": dataset, "model": "ensemble", "runs": len(runs)}
        for metric in ("accuracy", "macro_f1"):
            values = [float(row[metric]) for row in runs]
            entry[metric] = mean(values)
            entry[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(entry)

    curves = []
    demo_history = ROOT / "results" / "tables" / "demo_training_history.json"
    if demo_history.is_file():
        curves.append(json.loads(demo_history.read_text(encoding="utf-8")))
    for path in sorted((ROOT / "results" / "metrics").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("history") and result.get("run_id"):
            curves.append({"run_id": result["run_id"], "history": result["history"]})
    return {
        "models": summary, "curves": curves,
        "patient_runs": table("benchmark_patient_per_run.csv") + table("pilot_patient_per_run.csv"),
        "pilot_ensembles": table("pilot_ensemble_per_run.csv"),
    }


@api.get("/dataset/summary")
def dataset_summary():
    path = ROOT / "results" / "tables" / "dataset_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    return {
        "dataset_card": summary["dataset_card"],
        "leakage": summary["leakage_audit_e01"],
        "figures": [f"/figures/{Path(figure).name}" for figure in summary["figures"]],
    }


app.include_router(api)
app.include_router(api, prefix="/api", include_in_schema=False)
figures = ROOT / "results" / "figures"
app.mount("/figures", StaticFiles(directory=figures), name="figures")
app.mount("/api/figures", StaticFiles(directory=figures), name="api-figures")
dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
