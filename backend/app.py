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
    DISCLAIMER, MAX_BYTES, MODEL_IDS, ModelRegistry, decode_image, ensemble_prediction, explain, predict,
)
from backend.segmentation import INPUT_SIZE, PREPROCESSING, load_unet, segmentation_overlay

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
Dataset = Literal["figshare", "kaggle"]
Model = Literal["cnn", "resnet18", "mobilenetv2"]


def table(filename: str) -> list[dict]:
    path = TABLES / filename
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def result_json(filename):
    path = TABLES / filename
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    return None


def records(sources):
    rows = []
    for filename, fields in sources:
        data = result_json(filename)
        if data is not None:
            rows.append({**data, **fields})
    return rows


@asynccontextmanager
async def lifespan(app: FastAPI):
    directory = Path(os.environ.get("BRAINSCAN_CHECKPOINTS", ROOT / "checkpoints" / "demo"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        registry = ModelRegistry(directory, device, ROOT / "results" / "tables")
    except torch.cuda.OutOfMemoryError:
        registry = ModelRegistry(directory, torch.device("cpu"), ROOT / "results" / "tables")
    app.state.registry = registry
    app.state.unet = load_unet(directory)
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


def checked_image(data: bytes, registry: ModelRegistry, preprocessing: dict, dataset: str):
    try:
        image = decode_image(data, dataset, preprocessing)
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
    image = checked_image(image_input(file), registry, entry.payload["config"]["preprocessing"], dataset_track)
    with registry.lock:
        return predict(entry, image)


@api.post("/explain")
def explain_image(
    request: Request, file: UploadFile, model_id: Model = Form(),
    dataset_track: Dataset = Form(), method: Literal["gradcam", "occlusion"] = Form("gradcam"),
):
    registry, entry = registered_model(request, dataset_track, model_id)
    image = checked_image(image_input(file), registry, entry.payload["config"]["preprocessing"], dataset_track)
    with registry.lock:
        if entry.threshold is not None and predict(entry, image)["abstained"]:
            raise HTTPException(422, "The model abstained because its score was below the validation threshold.")
        return {"overlay_png_base64": explain(entry, image, method), "method": method, "disclaimer": DISCLAIMER}


@api.get("/segmentation")
def segmentation_status(request: Request):
    return {"available": request.app.state.unet is not None, "dataset_track": "figshare", "input_size": INPUT_SIZE}


@api.post("/segment")
def segment_image(request: Request, file: UploadFile, dataset_track: Literal["figshare"] = Form("figshare")):
    model = request.app.state.unet
    if model is None:
        raise HTTPException(404, "The Figshare U-Net checkpoint is unavailable.")
    registry = request.app.state.registry
    image = checked_image(image_input(file), registry, PREPROCESSING, dataset_track)
    return {**segmentation_overlay(model, image), "disclaimer": DISCLAIMER}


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
            profiles[key] = checked_image(data, registry, preprocessing, dataset_track)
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
    imported = ROOT / "BrainScan_Anil_18_Grouped_Custom_CNN_Runs (1)" / "results" / "metrics"
    for path in sorted(imported.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("history") and run.get("run_id"):
            curves.append({
                "run_id": run["run_id"],
                "label": f"Archived grouped CNN · fold {run['fold']}, seed {run['seed']}",
                "history": run["history"],
                "source": "archived",
            })
    for path in sorted((ROOT / "results" / "metrics").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("history") and result.get("run_id"):
            curves.append({"run_id": result["run_id"], "history": result["history"]})
    e05 = []
    for row in table("e05_leakage_inflation_cnn.csv"):
        e05.append({
            "dataset": row["dataset"],
            **{
                key: float(value) if value else None
                for key, value in row.items()
                if key.endswith("_mean") or key.startswith("delta_")
            },
        })
    return {
        "models": summary, "curves": curves,
        "e05_custom_cnn": e05,
        "e05_resnet18_figshare": [
            {
                "metric": row["metric"],
                "grouped": float(row["patient_grouped_mean"]),
                "image_level": float(row["image_level_mean"]),
                "delta": float(row["delta_mean"]),
                "pairs": int(row["n_pairs"]),
            }
            for row in table("e05_resnet18_figshare_summary.csv")
        ],
        "patient_runs": table("benchmark_patient_per_run.csv") + table("pilot_patient_per_run.csv"),
        "pilot_ensembles": table("pilot_ensemble_per_run.csv"),
        "reliability_figures": [
            {"path": f"/figures/{filename}", "label": label}
            for filename, label in (
                ("e08_robustness_across_runs.png", "Robustness under image perturbations"),
                ("e09_risk_coverage_figshare_cnn_patient_reviewed_s42_f0.png", "Figshare CNN risk and coverage"),
                ("e09_risk_coverage_figshare_resnet18_patient_reviewed_s42_f0.png", "Figshare ResNet18 risk and coverage"),
                ("e09_risk_coverage_figshare_mobilenetv2_patient_reviewed_s42_f0.png", "Figshare MobileNetV2 risk and coverage"),
                ("e09_risk_coverage_kaggle_cnn_grouped_s42_f0.png", "Kaggle CNN risk and coverage"),
            )
            if (figures / filename).is_file()
        ],
        "demo_class_intervals": table("demo_figshare_class_intervals.csv"),
        "failure_examples": [
            {"path": f"/figures/failure_figshare_{model}.png", "model": model}
            for model in MODEL_IDS
            if (figures / f"failure_figshare_{model}.png").is_file()
        ],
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


@api.get("/results/evidence")
def research_evidence():
    """Published aggregate experiment outputs used by Model Lab."""
    classes = defaultdict(list)
    for row in table("transfer_per_class.csv"):
        classes[row["dataset"], row["model"], row["class"]].append(row)
    transfer = [
        (f"cross_figshare_{model}_s42_f0.json", {"model": model})
        for model in MODEL_IDS
    ]
    transfer.extend([
        ("cross_kaggle_cnn_s42_f0.json", {"model": "cnn"}),
        ("cross_kaggle_cnn_s42_f0_slice_filtered.json", {"model": "cnn", "slice_filtered": True}),
    ])
    return {
        "paired": table("e03_resnet18_paired.csv"),
        "class_metrics": [
            {
                "dataset": dataset, "model": model, "class": label, "runs": len(runs),
                **{key: mean(float(row[key]) for row in runs) for key in ("precision", "recall", "f1")},
            }
            for (dataset, model, label), runs in sorted(classes.items())
        ],
        "model_cost": table("e04_performance_and_cost.csv"),
        "metadata": table("e06_metadata_baseline.csv"),
        "shortcut": result_json("e06_kaggle_image_check_cnn_s42_f0.json"),
        "mask_overlap": table("e07_mask_across_runs.csv"),
        "screening": records((f"image_screen_{dataset}.json", {}) for dataset in ("figshare", "kaggle")),
        "calibration": records(
            (f"e09_{dataset}_{model}_{split}_s{seed}_f0.json", {})
            for dataset, model, split, seeds in (
                ("figshare", "cnn", "patient_reviewed", (42, 123, 2026)),
                ("figshare", "resnet18", "patient_reviewed", (42,)),
                ("figshare", "mobilenetv2", "patient_reviewed", (42,)),
                ("kaggle", "cnn", "grouped", (42,)),
            )
            for seed in seeds
        ),
        "cross_dataset": records(transfer),
        "ablations": table("review_training_ablations.csv"),
        "ablation_pairs": table("review_ablation_paired.csv"),
        "training_compute": table("review_training_compute.csv"),
        "gradcam_randomization": records(
            (f"gradcam_randomization_figshare_{model}_s42_f0.json", {"model": model})
            for model in MODEL_IDS
        ),
        "onnx": result_json("onnx_figshare_cnn_s42_f0.json"),
        "efficientnet": table("efficientnet_b0_summary.csv"),
        "pilots": result_json("future_work_figshare.json") or [],
    }


app.include_router(api)
app.include_router(api, prefix="/api", include_in_schema=False)
figures = ROOT / "results" / "figures"
app.mount("/figures", StaticFiles(directory=figures), name="figures")
app.mount("/api/figures", StaticFiles(directory=figures), name="api-figures")
dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
