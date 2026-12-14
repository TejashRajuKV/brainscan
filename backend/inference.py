"""Load local checkpoints and run the same preprocessing used for evaluation."""

from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Lock
from functools import cached_property

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data.preprocessing import build_transforms, resize_224
from src.evaluation.probabilities import mean_probabilities
from src.explainability.attribution import gradcam, occlusion
from src.models.classifiers import build_classifier, cam_layer
from src.reliability.image_screen import ImageScreen
from src.utils.io import read_json, sha256_file


MODEL_IDS = ("cnn", "resnet18", "mobilenetv2")
DATASET_TRACKS = ("figshare", "kaggle")
MAX_BYTES = 10 * 1024 * 1024
DISCLAIMER = "Research prototype - not for clinical use."


@dataclass
class Checkpoint:
    model: nn.Module
    payload: dict
    device: torch.device
    temperature: float | None = None
    threshold: float | None = None
    checksum: str | None = None
    selective_metrics: dict | None = None

    @cached_property
    def normalize(self):
        return build_transforms(
            "val", in_channels=self.payload["config"]["model"]["in_channels"],
            mean=self.payload["norm_mean"], std=self.payload["norm_std"],
        )

    def logits(self, image: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(self.normalize(image)[None].to(self.device))[0].cpu()


def load_checkpoint(path: Path, device: torch.device) -> Checkpoint:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    dataset = payload["dataset"]
    classes = payload["class_names"]
    if classes != config["datasets"][dataset]["classes"]:
        raise ValueError(f"Class order mismatch in {path.name}")
    model = build_classifier(config["model"], len(classes), pretrained=False)
    model.load_state_dict(payload["state_dict"])
    checkpoint = Checkpoint(model.to(device).eval(), payload, device, checksum=sha256_file(path))
    sidecar = path.with_suffix(".calibration.json")
    if sidecar.exists():
        calibration = read_json(sidecar)
        if calibration["checkpoint_sha256"] != checkpoint.checksum:
            raise ValueError(f"Calibration checksum mismatch in {sidecar.name}")
        temperature, threshold = calibration["temperature"], calibration["threshold"]
        if not (isfinite(temperature) and temperature > 0 and 0 <= threshold <= 1):
            raise ValueError(f"Invalid calibration parameters in {sidecar.name}")
        checkpoint.temperature, checkpoint.threshold = temperature, threshold
    return checkpoint


def decode_image(data: bytes, dataset: str, preprocessing: dict) -> torch.Tensor:
    with Image.open(BytesIO(data)) as source:
        if source.format not in ("PNG", "JPEG") or getattr(source, "n_frames", 1) != 1:
            raise ValueError("Choose a single-frame PNG or JPEG image.")
        if min(source.size) < 16 or source.width * source.height > 16_000_000:
            raise ValueError("Choose an image at least 16 × 16 pixels and at most 16 megapixels.")
        if dataset == "figshare" and source.mode in ("I", "I;16", "I;16B", "I;16L"):
            pixels = np.asarray(source, dtype=np.float32)
            scale = max(float(np.percentile(pixels, preprocessing["figshare_percentile"])), 1.0)
        else:
            pixels = np.asarray(source.convert("L"), dtype=np.float32)
            scale = 255.0
    pixels = np.clip(pixels / scale, 0, 1)
    image = resize_224(pixels, preprocessing["image_size"])
    if image.std() < 0.01:
        raise ValueError("This image is nearly uniform.")
    return torch.from_numpy(image.copy()).unsqueeze(0)


def predict(checkpoint: Checkpoint, image: torch.Tensor) -> dict:
    logits = checkpoint.logits(image)
    raw_probs = logits.softmax(dim=0)
    probs = (logits / (checkpoint.temperature or 1.0)).softmax(dim=0)
    index = int(probs.argmax())
    confidence = float(probs[index])
    classes = checkpoint.payload["class_names"]
    abstained = checkpoint.threshold is not None and confidence < checkpoint.threshold
    return {
        "model_id": checkpoint.payload["config"]["model"]["name"],
        "dataset_track": checkpoint.payload["dataset"], "classes": classes,
        "probabilities": probs.tolist(), "predicted": classes[index], "confidence": confidence,
        "calibrated": checkpoint.temperature is not None,
        "low_confidence": None if checkpoint.threshold is None else abstained,
        "abstained": abstained,
        "threshold": checkpoint.threshold,
        "raw_confidence": float(raw_probs[index]),
        "abstention_reason": "below_confidence_threshold" if abstained else None,
        "selective_metrics": checkpoint.selective_metrics,
        "disclaimer": DISCLAIMER,
    }


def ensemble_prediction(results: dict, dataset: str) -> dict | None:
    if set(results) != set(MODEL_IDS) or any(result["abstained"] for result in results.values()):
        return None
    members = [results[model_id] for model_id in MODEL_IDS]
    classes = members[0]["classes"]
    if any(member["classes"] != classes for member in members):
        return None
    probabilities = mean_probabilities([member["probabilities"] for member in members])
    index = int(probabilities.argmax())
    return {
        "model_id": "ensemble", "dataset_track": dataset, "classes": classes,
        "probabilities": probabilities.tolist(), "predicted": classes[index],
        "confidence": float(probabilities[index]), "calibrated": False, "abstained": False,
        "disclaimer": DISCLAIMER,
    }


def explain(checkpoint: Checkpoint, image: torch.Tensor, method: str) -> str:
    model, device = checkpoint.model, checkpoint.device
    if method == "gradcam":
        heat, _, _ = gradcam(model, cam_layer(model), checkpoint.normalize(image)[None].to(device))
        heat = heat[0]
    else:
        target = int(checkpoint.logits(image).argmax())
        heat = occlusion(model, image, checkpoint.normalize, target, device).clamp_min(0)
        heat /= heat.max().clamp_min(1e-12)
    gray = image[0].numpy()
    opacity = heat.numpy()[..., None] * 0.7
    rgb = gray[..., None] * (1 - opacity) + np.array([1.0, 0.30, 0.05]) * opacity
    buffer = BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")


class ModelRegistry:
    def __init__(self, directory: Path, device: torch.device, calibration_tables: Path | None = None):
        self.directory = directory
        self.device = device
        self.calibration_tables = calibration_tables
        self.models: dict[tuple[str, str], Checkpoint] = {}
        self.screens: dict[str, ImageScreen] = {}
        self.lock = Lock()
        self.screen_checksums: dict[str, str] = {}
        for dataset in DATASET_TRACKS:
            screen = directory / f"{dataset}.image-screen.json"
            if screen.is_file():
                record = read_json(screen)
                if record.get("dataset") != dataset:
                    raise ValueError(f"Image screen does not match {dataset}")
                self.screens[dataset] = ImageScreen.from_record(record)
                self.screen_checksums[dataset] = sha256_file(screen)
        self.refresh()

    def refresh(self):
        """Discover newly installed checkpoints while keeping loaded models stable."""
        with self.lock:
            pending = [
                (dataset, model, self.directory / f"{dataset}_{model}.pt")
                for dataset in DATASET_TRACKS for model in MODEL_IDS
                if (dataset, model) not in self.models and (self.directory / f"{dataset}_{model}.pt").is_file()
            ]
            if not pending:
                return
            calibration = {}
            if self.calibration_tables is not None:
                for path in self.calibration_tables.glob("e09_*.json"):
                    record = read_json(path)
                    key = (record["checkpoint_sha256"], record["temperature"], record["threshold"])
                    calibration[key] = record
            for dataset, model, path in pending:
                try:
                    checkpoint = load_checkpoint(path, self.device)
                except torch.cuda.OutOfMemoryError:
                    checkpoint = load_checkpoint(path, torch.device("cpu"))
                if (checkpoint.payload["dataset"], checkpoint.payload["config"]["model"]["name"]) != (dataset, model):
                    raise ValueError(f"Checkpoint does not match its registered name: {path.name}")
                key = (checkpoint.checksum, checkpoint.temperature, checkpoint.threshold)
                evidence = calibration.get(key)
                if evidence is not None:
                    checkpoint.selective_metrics = {field: evidence[field] for field in (
                        "n_test", "test_coverage", "test_accepted_accuracy", "run_id",
                    )}
                    paired = evidence.get("image_screen")
                    if paired and paired["parameters_sha256"] == self.screen_checksums.get(dataset):
                        checkpoint.selective_metrics["image_screen"] = paired
                self.models[dataset, model] = checkpoint
