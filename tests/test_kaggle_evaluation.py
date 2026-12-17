import numpy as np
import pandas as pd
import pytest

from experiments.kaggle_models import publish_evaluation as study
from src.utils.io import read_json, write_json


def test_report_selects_pair_and_threshold_before_test(monkeypatch, tmp_path):
    classes = list(study.LABELS)
    truth = np.arange(len(classes))
    cases = ["a", "b", "c", "d"]
    model1 = np.asarray([[.8, .1, .05, .05], [.4, .3, .2, .1],
                         [.05, .05, .8, .1], [.05, .05, .1, .8]])
    model2 = np.asarray([[.4, .45, .1, .05], [.1, .8, .05, .05],
                         [.05, .05, .8, .1], [.05, .05, .1, .8]])
    output = tmp_path / "published"
    predictions = {"cnn": model1, "resnet18": model2}
    receipts = []
    digest = study.frozen_digest()
    for name in predictions:
        run_id = f"kaggle_{name}_unique_clean_s42_f0"
        (tmp_path / f"{run_id}_best.pt").write_bytes(name.encode())
        receipt = tmp_path / f"{run_id}.json"
        write_json({"dataset": "kaggle", "model": name, "class_names": classes, "seed": 42,
                    "fold": 0, "split_file": study.SPLIT.name, "run_id": run_id}, receipt)
        receipts.append(receipt)

    def infer(_checkpoint, partition, _digest, _device, _cache, receipt):
        if partition == "test":
            assert read_json(output / "validation_selection.json")["pair"] == ["cnn", "resnet18"]
        return pd.DataFrame(predictions[receipt["model"]], index=cases, columns=classes), truth

    monkeypatch.setattr(study, "infer_split", infer)
    study.publish(receipts, tmp_path, output)
    report = read_json(output / "evaluation.json")
    assert report["split_sha256"] == digest
    assert report["ensemble"]["macro_f1"] == 1
    assert report["ensemble"]["weakest_class"] == "meningioma"
    assert report["models"]["cnn"]["confusion"][1][0] == 1
    assert report["models"]["cnn"]["examples"][1]["true"] == "meningioma"
    assert report["models"]["cnn"]["selective"]["total"] == 4
    assert report["external"] is None


def test_abstention_counts_low_confidence_without_changing_labels():
    scores = np.asarray([[.8, .2], [.55, .45], [.1, .9]])
    result = study.selective(np.array([0, 1, 1]), scores, .6)
    assert result == {"total": 3, "answered": 2, "coverage": 2 / 3, "accepted_accuracy": 1.0}
    assert study.selective(np.array([0, 1, 1]), scores, 1)["accepted_accuracy"] is None
    assert study.threshold_for_coverage(scores, 2 / 3) == pytest.approx(.8)


def test_external_audit_rejects_transformed_duplicate(tmp_path, monkeypatch):
    from PIL import Image
    from src.data.inventory import compute_image_hashes_and_stats
    from src.utils.io import sha256_file

    image = Image.fromarray(np.random.default_rng(12).integers(0, 256, (120, 120), dtype=np.uint8))
    reference = tmp_path / "reference.png"
    image.save(reference)
    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "flipped.png")
    reference_hashes = compute_image_hashes_and_stats(image)
    pd.DataFrame([{"image_id": "reference", "dataset": "kaggle", "is_corrupt": False,
                   "sha256": sha256_file(reference), "phash": reference_hashes["phash"]}]).to_csv(
        tmp_path / "dataset_manifest.csv", index=False)
    pd.DataFrame([{"image_id": "reference", "decoded_sha256": reference_hashes["decoded_sha256"]}]).to_csv(
        tmp_path / "inventory_details.csv", index=False)
    path = tmp_path / "cases.csv"
    pd.DataFrame([{"id": "test", "kind": "real_mri", "path": "flipped.png", "source": "fixture",
                   "label": "glioma", "label_evidence": "fixture label"}]).to_csv(path, index=False)
    monkeypatch.setattr(study, "MANIFESTS", tmp_path)
    assert study.challenge_cases(path)[0][2] == "Kaggle match"


def test_margin_crop_keeps_resolution():
    import torch
    from src.data.preprocessing import crop_margin
    image = torch.zeros(1, 20, 20)
    image[:, 2:18, 2:18] = 1
    cropped = crop_margin(image, .10)
    assert cropped.shape == image.shape
    assert torch.allclose(cropped, torch.ones_like(cropped))
