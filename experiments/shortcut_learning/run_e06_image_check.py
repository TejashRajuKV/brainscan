"""Measure border sensitivity and tumour presence on the frozen Kaggle holdout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.evaluation.study import STUDY_SPLITS, load_study_checkpoint
from src.reliability.image_screen import ImageScreen
from src.training.train_cnn import select_device
from src.utils.io import ensure_dir, read_json, sha256_file, write_json


def presence_metrics(labels, predicted, accepted):
    truth = labels[accepted]
    calls = predicted[accepted]
    tn = np.count_nonzero(~truth & ~calls)
    fp = np.count_nonzero(~truth & calls)
    fn = np.count_nonzero(truth & ~calls)
    tp = np.count_nonzero(truth & calls)
    return {
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "abstained_tumour": int((labels & ~accepted).sum()),
        "abstained_no_tumour": int((~labels & ~accepted).sum()),
        "coverage": float(accepted.mean()),
        "sensitivity_accepted": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_accepted": float(tn / (tn + fp)) if tn + fp else None,
    }


@torch.inference_mode()
def run(checkpoint: Path, cache_dir: Path, image_screen: Path, output: Path, device: str) -> dict:
    device = select_device(device)
    study = load_study_checkpoint(checkpoint, device, cache_dir=cache_dir)
    metadata = study.metadata
    if metadata["dataset"] != "kaggle" or metadata["split_file"] != STUDY_SPLITS["kaggle"]:
        raise ValueError("Expected a checkpoint trained on the frozen grouped Kaggle split.")
    classes = metadata["class_names"]
    no_tumour = classes.index("notumor")
    digest = sha256_file(checkpoint)
    calibration_path = checkpoint.with_suffix(".calibration.json")
    calibration = read_json(calibration_path)
    if calibration["checkpoint_sha256"] != digest:
        raise ValueError("Calibration does not match the checkpoint.")
    screen_record = read_json(image_screen)
    if (screen_record["dataset"], screen_record["split_sha256"], screen_record["fold"]) != (
        "kaggle", metadata["split_sha256"], metadata["fold"],
    ):
        raise ValueError("Image screen must match the frozen split and fold.")
    screen = ImageScreen.from_record(screen_record)

    labels, screen_pass = [], []
    probabilities = {name: [] for name in ("clean", "border_only", "centre_only")}
    border_fraction = 0.10
    for images, targets, _ in DataLoader(study.test, batch_size=32):
        labels.extend(targets.tolist())
        screen_pass.extend(not screen.rejects(image[0].numpy()) for image in images)
        height, width = images.shape[-2:]
        dy, dx = round(height * border_fraction), round(width * border_fraction)
        border = torch.ones((height, width), dtype=torch.bool)
        border[dy:height - dy, dx:width - dx] = False
        fill = metadata["norm_mean"]
        for name, batch in (
            ("clean", images),
            ("border_only", images.masked_fill(~border, fill)),
            ("centre_only", images.masked_fill(border, fill)),
        ):
            inputs = torch.stack([study.normalize(image) for image in batch]).to(device)
            logits = study.model(inputs).float() / calibration["temperature"]
            probabilities[name].append(logits.softmax(dim=1).cpu().numpy())

    targets = np.asarray(labels)
    actual = targets != no_tumour
    result = {
        "dataset": "kaggle",
        "model": metadata["config"]["model"]["name"],
        "fold": metadata["fold"],
        "seed": metadata["seed"],
        "checkpoint_sha256": digest,
        "split_sha256": metadata["split_sha256"],
        "calibration_sha256": sha256_file(calibration_path),
        "image_screen_sha256": sha256_file(image_screen),
        "n_test": len(targets),
        "class_order": classes,
        "border_fraction_per_edge": border_fraction,
        "mask_fill": fill,
        "four_class_chance_balanced_accuracy": 1 / len(classes),
        "four_class_inputs": {},
    }
    for name, batches in probabilities.items():
        probs = np.concatenate(batches)
        prediction = probs.argmax(axis=1)
        result["four_class_inputs"][name] = {
            "balanced_accuracy": float(balanced_accuracy_score(targets, prediction)),
            "macro_f1": float(f1_score(targets, prediction, average="macro")),
            "macro_roc_auc_ovr": float(roc_auc_score(targets, probs, multi_class="ovr", average="macro")),
        }
        if name == "clean":
            # The workspace uses the winning four-class label. Its confidence gate
            # is also four-class, so a rejected slice remains an abstention here.
            detected = prediction != no_tumour
            accepted = (probs.max(axis=1) >= calibration["threshold"]) & np.asarray(screen_pass)
            result["tumour_presence"] = {
                "roc_auc": float(roc_auc_score(actual, 1 - probs[:, no_tumour])),
                "all_slices": presence_metrics(actual, detected, np.ones(len(actual), dtype=bool)),
                "screen_and_confidence": presence_metrics(actual, detected, accepted),
            }
    tables = ensure_dir(output / "tables")
    name = f"{result['model']}_s{result['seed']}_f{result['fold']}"
    write_json(result, tables / f"e06_kaggle_image_check_{name}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--image-screen", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(run(args.checkpoint, args.cache_dir, args.image_screen, args.output, args.device))
