"""Verify the standalone Kaggle ResNet18 leakage sensitivity runs."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data.kaggle_linked import NAME, validate_linked_split
from src.utils.config import get_project_root
from src.utils.io import read_json, sha256_file, write_json


def verify(folder: Path, tag: str, model: str = "resnet18"):
    run = f"kaggle_{model}_{tag}_s42_f0"
    receipt = read_json(folder / "metrics" / f"{run}.json")
    predictions = folder / "predictions" / f"{run}.csv"
    checkpoint = folder / "checkpoints" / f"{run}_best.pt"
    root = get_project_root() / "data/manifests"
    split = root / f"splits_kaggle_{tag}.csv"
    if tag == "linked":
        validate_linked_split(root, root / NAME)
    for path, field in [(split, "split"), (predictions, "predictions"), (checkpoint, "checkpoint")]:
        if sha256_file(path) != receipt[field + "_sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
    test = pd.read_csv(split).query("split == 'test'").set_index("image_id")
    labels = pd.read_csv(root / "dataset_manifest.csv").set_index("image_id").label_id
    data = pd.read_csv(predictions).set_index("image_id", verify_integrity=True)
    if set(test.index) != set(data.index) or not data.true.eq(labels.loc[data.index]).all():
        raise ValueError("Predictions do not match the full test partition")
    best = max(receipt["history"], key=lambda item: item["val_macro_f1"])
    if best["epoch"] != receipt["best_epoch"] or receipt["run_id"] != run:
        raise ValueError("Run or validation checkpoint mismatch")
    scores = {"accuracy": accuracy_score(data.true, data.pred),
              "macro_f1": f1_score(data.true, data.pred, average="macro")}
    if any(abs(receipt["test_metrics"][key] - value) > 1e-8 for key, value in scores.items()):
        raise ValueError("Test metrics differ from saved predictions")
    return {
        "run_id": run, "test_images": len(test), "epochs": len(receipt["history"]),
        "best_epoch": best["epoch"], "train_macro_f1": best["train_macro_f1"],
        "val_macro_f1": best["val_macro_f1"], "test": scores,
        **{k: receipt[k] for k in ("split_sha256", "predictions_sha256", "checkpoint_sha256")},
    }, receipt["config"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grouped", type=Path)
    parser.add_argument("linked", type=Path)
    args = parser.parse_args()
    original, base_config = verify(args.grouped, "grouped")
    linked, config = verify(args.linked, "linked")
    if any(config[key] != base_config[key] for key in ("training", "model", "preprocessing")):
        raise ValueError("Settings differ between runs")
    write_json([original, linked], get_project_root() / "results/tables/resnet18_linked.json")
