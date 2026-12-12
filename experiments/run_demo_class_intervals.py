"""Compute held-out class intervals from predictions for the local Figshare demo."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splitting import figshare_review_groups
from src.evaluation.compare import group_intervals
from src.evaluation.study import STUDY_SPLITS, frozen_split, study_manifest
from src.utils.io import read_json, sha256_file


def class_scores(matrix: np.ndarray) -> np.ndarray:
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    predicted = matrix.sum(axis=-2)
    actual = matrix.sum(axis=-1)
    metrics = ((correct, predicted), (correct, actual), (2 * correct, predicted + actual))
    return np.stack([
        np.divide(numerator, denom, out=np.zeros_like(correct, dtype=float), where=denom > 0)
        for numerator, denom in metrics
    ], axis=-1)


def summarize(sources: list[Path], output: Path, draws: int) -> None:
    path, digest = frozen_split(STUDY_SPLITS["figshare"])
    splits = pd.read_csv(path).query("split == 'test'")
    manifest = study_manifest("figshare")
    labels = sorted(manifest["label"].unique())
    ids = {label: index for index, label in enumerate(labels)}
    rows = []
    for source in sources:
        run = read_json(source / "run.json")
        if run["dataset"] != "figshare" or run["split_sha256"] != digest:
            raise ValueError(f"Unexpected split for {source}")
        test = manifest.loc[splits.loc[splits["fold"] == run["fold"], "image_id"]]
        prediction_path = source / "predictions.csv"
        predictions = pd.read_csv(prediction_path).set_index("image_id", verify_integrity=True)
        if not set(test.index) == set(predictions.index):
            raise ValueError(f"Unexpected test membership for {source}")
        predictions = predictions.reindex(test.index)
        if not predictions["true"].equals(test["label"].rename("true")):
            raise ValueError(f"Prediction labels disagree with the manifest for {source}")
        data = predictions[["true", "pred"]].apply(lambda values: values.map(ids))
        if data.isna().any().any():
            raise ValueError(f"Unrecognized class for {source}")
        data["group"] = figshare_review_groups(test["patient_id"])
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(matrix, (data["true"], data["pred"]), 1)
        scores = class_scores(matrix)
        limits = group_intervals(data, len(labels), draws, run["seed"], scorer=class_scores)
        prediction_digest = sha256_file(prediction_path)
        for index, label in enumerate(labels):
            entry = {
                "model": run["model"], "fold": run["fold"], "seed": run["seed"], "class": label,
                "support": int(matrix[index].sum()), "bootstrap_draws": draws,
                "predictions_sha256": prediction_digest, "checkpoint_sha256": run["checkpoint_sha256"],
            }
            for metric_index, metric in enumerate(("precision", "recall", "f1")):
                entry[metric] = scores[index, metric_index]
                entry[f"{metric}_ci_low"], entry[f"{metric}_ci_high"] = limits[:, index, metric_index]
            rows.append(entry)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results/tables/demo_figshare_class_intervals.csv"))
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    summarize(args.sources, args.output, args.draws)
