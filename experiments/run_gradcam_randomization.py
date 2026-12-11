"""Compare trained Grad-CAM maps against randomized weights at fixed target classes."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Subset

from src.evaluation.study import load_study_checkpoint
from src.explainability.attribution import gradcam
from src.models.classifiers import cam_layer, transfer_head
from src.training.train_cnn import select_device
from src.utils.io import ensure_dir, sha256_file, write_json


def similarity(first: np.ndarray, second: np.ndarray) -> float | None:
    first, second = rankdata(first.ravel()), rankdata(second.ravel())
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def reset_weights(model) -> None:
    for layer in model.modules():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()


def run(checkpoint: Path, cache: Path, output: Path, device: torch.device, per_class: int) -> dict:
    study = load_study_checkpoint(checkpoint, device, cache_dir=cache)
    metadata = study.metadata
    model_id = metadata["config"]["model"]["name"]
    torch.manual_seed(947)
    random_head = deepcopy(study.model)
    reset_weights(random_head.head if model_id == "cnn" else transfer_head(random_head))
    random_all = deepcopy(study.model)
    reset_weights(random_all)
    indexes = pd.DataFrame({"id": study.test.image_ids, "label": study.test.label_ids})
    selected = indexes.sort_values("id").groupby("label").sample(n=per_class, random_state=947)
    rows = []
    for images, labels, ids in DataLoader(Subset(study.test, selected.index.tolist()), batch_size=8):
        x = torch.stack([study.normalize(image) for image in images]).to(device)
        trained, probabilities, _ = gradcam(study.model, cam_layer(study.model), x)
        targets = probabilities.argmax(dim=1)
        for stage, randomized in (("head", random_head), ("all", random_all)):
            heat, _, _ = gradcam(randomized, cam_layer(randomized), x, targets=targets)
            for index, image_id in enumerate(ids):
                rows.append({
                    "image_id": image_id, "true": metadata["class_names"][int(labels[index])],
                    "target": metadata["class_names"][int(targets[index])], "randomized": stage,
                    "spearman": similarity(trained[index].numpy(), heat[index].numpy()),
                    "trained_flat": bool(trained[index].max() == 0),
                    "randomized_flat": bool(heat[index].max() == 0),
                })
    table = pd.DataFrame(rows)
    tables = ensure_dir(output / "tables")
    stem = f"gradcam_randomization_{metadata['dataset']}_{model_id}_s{metadata['seed']}_f{metadata['fold']}"
    table.to_csv(tables / f"{stem}.csv", index=False)
    result = {
        "checkpoint_sha256": sha256_file(checkpoint), "split_sha256": metadata["split_sha256"],
        "seed": 947, "images_per_class": per_class,
        "stages": {
            stage: {
                "n": len(group), "n_defined": int(group.spearman.count()),
                "median_spearman": float(group.spearman.median()) if group.spearman.notna().any() else None,
                "randomized_flat": int(group.randomized_flat.sum()),
            } for stage, group in table.groupby("randomized")
        },
    }
    write_json(result, tables / f"{stem}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--per-class", type=int, default=12)
    args = parser.parse_args()
    print(run(args.checkpoint, args.cache_dir, args.output, select_device(args.device), args.per_class))
