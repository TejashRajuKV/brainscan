"""Summarize the completed Figshare pretrained split comparison."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.run_transfer import completed
from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split
from src.utils.config import load_config, resolve_path
from src.utils.io import ensure_dir, read_json


def summarize(config_path: Path, results: Path, checkpoints: Path) -> Path:
    config = load_config(config_path)
    model = config["model"]["name"]
    classes = config["datasets"]["figshare"]["classes"]
    rows = []
    for tag, filename in (
        ("patient_reviewed", STUDY_SPLITS["figshare"]),
        ("imagelevel", "splits_figshare_imagelevel.csv"),
    ):
        _, digest = frozen_split(filename)
        for fold in range(5):
            for seed in SEEDS:
                run = f"figshare_{model}_{tag}_s{seed}_f{fold}"
                if not completed(results, checkpoints, run, digest, config):
                    raise ValueError(f"Missing or mismatched pretrained E05 receipt: {run}")
                receipt = read_json(results / "metrics" / f"{run}.json")
                metrics = receipt["test_metrics"]
                rows.append({
                    "regime": tag, "fold": fold, "seed": seed, "split_sha256": digest,
                    "device": receipt["device"],
                    "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                    **{f"f1_{name}": metrics["per_class"][name]["f1"] for name in classes},
                })
    frame = pd.DataFrame(rows)
    metrics_columns = ["accuracy", "macro_f1", *(f"f1_{name}" for name in classes)]
    clean = frame.query("regime == 'patient_reviewed'").set_index(["fold", "seed"])
    control = frame.query("regime == 'imagelevel'").set_index(["fold", "seed"])
    delta = control[metrics_columns] - clean[metrics_columns]
    summary = pd.DataFrame({
        "patient_grouped_mean": clean[metrics_columns].mean(),
        "image_level_mean": control[metrics_columns].mean(),
        "delta_mean": delta.mean(), "delta_sd_across_matched_runs": delta.std(),
        "n_pairs": len(delta),
    })
    output = ensure_dir(results / "tables")
    frame.to_csv(output / f"e05_{model}_figshare_runs.csv", index=False)
    path = output / f"e05_{model}_figshare_summary.csv"
    summary.to_csv(path, index_label="metric")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    args = parser.parse_args()
    print(summarize(args.config, resolve_path(args.results), resolve_path(args.checkpoints)))
