import base64
from io import BytesIO

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app
from backend.inference import MAX_BYTES
from src.models.classifiers import build_classifier
from src.reliability.image_screen import ImageScreen, image_features
from src.utils.config import load_config
from src.utils.io import sha256_file, write_json


@pytest.fixture
def client(tmp_path, monkeypatch):
    config = load_config("configs/cnn.yaml")
    config["model"]["channels"] = [2, 4, 8, 16]
    config["preprocessing"]["image_size"] = 32
    classes = config["datasets"]["figshare"]["classes"]
    model = build_classifier(config["model"], len(classes), pretrained=False)
    path = tmp_path / "figshare_cnn.pt"
    torch.save({
        "state_dict": model.state_dict(), "class_names": classes, "config": config,
        "dataset": "figshare", "norm_mean": 0.2, "norm_std": 0.2,
    }, path)
    write_json({"checkpoint_sha256": sha256_file(path), "temperature": 1.4, "threshold": 1.0},
               path.with_suffix(".calibration.json"))
    monkeypatch.setenv("BRAINSCAN_CHECKPOINTS", str(tmp_path))
    with TestClient(app) as value:
        yield value


def upload(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return {"file": ("scan.png", stream.getvalue(), "image/png")}


MODEL = {"dataset_track": "figshare", "model_id": "cnn"}


def test_research_summaries(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/models").json() == [dict(MODEL, calibrated=True, image_screen=False)]
    results = client.get("/results/summary").json()
    assert sum(row["runs"] for row in results["models"]) == 54
    e05 = {row["dataset"]: row for row in results["e05_custom_cnn"]}
    assert e05["figshare"]["delta_f1_notumor"] is None
    for row in e05.values():
        assert row["delta_macro_f1"] == pytest.approx(row["leaky_macro_f1_mean"] - row["clean_macro_f1_mean"])
    resnet = {row["metric"]: row for row in results["e05_resnet18_figshare"]}
    assert resnet["macro_f1"]["pairs"] == 15
    assert resnet["macro_f1"]["delta"] == pytest.approx(
        resnet["macro_f1"]["image_level"] - resnet["macro_f1"]["grouped"]
    )
    assert results["reliability_figures"]
    for figure in results["reliability_figures"]:
        assert client.get(figure["path"]).status_code == 200
    intervals = results["demo_class_intervals"]
    assert {(row["model"], row["class"]) for row in intervals} == {
        (model, label)
        for model in ("cnn", "resnet18", "mobilenetv2")
        for label in ("glioma", "meningioma", "pituitary")
    }
    assert all(0 <= float(row["f1_ci_low"]) <= float(row["f1_ci_high"]) <= 1 for row in intervals)
    assert {figure["model"] for figure in results["failure_examples"]} == {"cnn", "resnet18", "mobilenetv2"}
    for figure in results["failure_examples"]:
        assert client.get(figure["path"]).status_code == 200
    dataset = client.get("/dataset/summary").json()
    assert dataset["dataset_card"]["figshare"]["total_images"] == 3064
    assert client.get(dataset["figures"][0]).status_code == 200


def test_predict_and_explain(client):
    files = upload(np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1)))
    prediction = client.post("/predict", data=MODEL, files=files)
    assert prediction.status_code == 200, prediction.text
    result = prediction.json()
    assert result["calibrated"] and isinstance(result["low_confidence"], bool)
    assert sum(result["probabilities"]) == pytest.approx(1)
    assert result["predicted"] == result["classes"][int(np.argmax(result["probabilities"]))]
    assert result["abstained"]
    assert client.post("/explain", data=MODEL, files=files).status_code == 422
    client.app.state.registry.models["figshare", "cnn"].threshold = 0.0
    for method in ("gradcam", "occlusion"):
        response = client.post("/explain", data=dict(MODEL, method=method), files=files)
        assert response.status_code == 200, response.text
        assert response.json()["method"] == method
        with Image.open(BytesIO(base64.b64decode(response.json()["overlay_png_base64"]))) as overlay:
            assert overlay.size == (32, 32)


def test_upload_validation_and_missing_checkpoint(client):
    flat = upload(np.zeros((32, 32), dtype=np.uint8))
    assert client.post("/predict", data=MODEL, files=flat).status_code == 422
    unreadable = {"file": ("scan.png", b"invalid", "image/png")}
    assert client.post("/predict", data=MODEL, files=unreadable).status_code == 422
    oversized = {"file": ("scan.png", b"a" * (MAX_BYTES + 1), "image/png")}
    assert client.post("/predict", data=MODEL, files=oversized).status_code == 413
    assert client.post("/predict", data=dict(MODEL, model_id="resnet18"), files=flat).status_code == 404


def test_compare_reports_available_and_missing_models(client):
    files = upload(np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1)))
    response = client.post("/compare", data={"dataset_track": "figshare"}, files=files)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["missing_models"] == ["resnet18", "mobilenetv2"]
    assert result["models"]["cnn"]["overlay_png_base64"] is None
    assert result["models"]["cnn"]["abstained"]
    assert result["ensemble"] is None


def test_all_models_compare_and_screen_rejects_before_prediction(client):
    registry = client.app.state.registry
    for name in ("resnet18", "mobilenetv2"):
        config = load_config(f"configs/{name}.yaml")
        config["preprocessing"]["image_size"] = 32
        classes = config["datasets"]["figshare"]["classes"]
        model = build_classifier(config["model"], len(classes), pretrained=False).eval()
        torch.save({
            "config": config, "dataset": "figshare", "class_names": classes,
            "norm_mean": None, "norm_std": None, "state_dict": model.state_dict(),
        }, registry.directory / f"figshare_{name}.pt")
    files = upload(np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1)))
    response = client.post("/compare", data={"dataset_track": "figshare"}, files=files)
    assert response.status_code == 200, response.text
    assert not response.json()["missing_models"]
    assert all(name == prediction["model_id"] for name, prediction in response.json()["models"].items())

    assert response.json()["ensemble"] is None
    registry.models["figshare", "cnn"].threshold = 0.0
    approved = client.post("/compare", data={"dataset_track": "figshare"}, files=files).json()
    probabilities = np.mean([model["probabilities"] for model in approved["models"].values()], axis=0)
    assert approved["ensemble"]["probabilities"] == pytest.approx(probabilities)
    assert all(model["overlay_png_base64"] for model in approved["models"].values())

    dimension = len(image_features(np.zeros((32, 32))))
    registry.screens["figshare"] = ImageScreen(np.zeros(dimension), np.eye(dimension), 0.01)
    assert client.post("/predict", data=MODEL, files=files).status_code == 422
    assert client.post("/compare", data={"dataset_track": "figshare"}, files=files).status_code == 422
