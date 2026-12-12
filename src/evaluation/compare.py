"""Summarize E03/E04 using predictions from matching held-out images."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.data.splitting import figshare_review_groups
from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split, study_manifest
from src.utils.config import resolve_path
from src.utils.io import read_json, sha256_file

MODELS = ("custom_cnn", "resnet18", "mobilenetv2")


def score_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return accuracy and fixed-class macro-F1 over the last two axes."""
    correct = np.diagonal(matrix, axis1=-2, axis2=-1)
    denominator = matrix.sum(axis=-2) + matrix.sum(axis=-1)
    f1 = np.divide(2 * correct, denominator, out=np.zeros_like(correct, dtype=float), where=denominator > 0)
    return np.stack((correct.sum(axis=-1) / matrix.sum(axis=(-2, -1)), f1.mean(axis=-1)), axis=-1)


def group_intervals(
    data: pd.DataFrame, classes: int, draws: int, seed: int, columns: tuple[str, ...] = ("pred",),
    *, scorer=score_matrix,
) -> np.ndarray:
    """Bootstrap whole groups; paired models receive identical group draws."""
    group_index, groups = pd.factorize(data["group"])
    counts = np.zeros((len(groups), len(columns), classes, classes), dtype=np.int64)
    for model, column in enumerate(columns):
        np.add.at(counts[:, model], (group_index, data["true"].to_numpy(), data[column].to_numpy()), 1)
    rng = np.random.default_rng(seed)
    bootstrap = []
    flat = counts.reshape(len(groups), -1)
    for start in range(0, draws, 128):
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=min(128, draws - start))
        scores = scorer((weights @ flat).reshape(-1, len(columns), classes, classes))
        bootstrap.append(scores[:, -1] - scores[:, 0] if len(columns) > 1 else scores[:, 0])
    return np.percentile(np.concatenate(bootstrap), (2.5, 97.5), axis=0)


def add_intervals(row: dict, limits: np.ndarray, prefix: str = "") -> None:
    for index, metric in enumerate(("accuracy", "macro_f1")):
        row[f"{prefix}{metric}_ci_low"], row[f"{prefix}{metric}_ci_high"] = limits[:, index]


def load_predictions(path: Path, metadata: dict, test: pd.DataFrame) -> pd.DataFrame:
    if sha256_file(path) != metadata["predictions_sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    predictions = pd.read_csv(path).set_index("image_id", verify_integrity=True)
    if set(test.index) != set(predictions.index):
        raise ValueError(f"Predictions do not cover exactly the frozen test images: {path}")
    predictions = predictions.reindex(test.index)
    if not np.array_equal(predictions["true"], test["label_id"]):
        raise ValueError(f"Prediction labels disagree with the manifest: {path}")
    predictions["group"] = test["group"]
    predictions["confidence"] = predictions[[f"prob_{label}" for label in metadata["class_names"]]].max(axis=1)
    return predictions


def plot_confusions(output: Path, runs: list[dict]) -> None:
    for (dataset, model), matching in pd.DataFrame(runs).groupby(["dataset", "model"]):
        classes = matching["class_names"].iloc[0]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
        for axis, column, fmt, title in zip(
            axes, ("counts", "normalized"), ("d", ".2f"), ("Pooled counts", "Mean row proportions"),
        ):
            matrices = np.stack(matching[column].tolist())
            values = matrices.sum(axis=0) if column == "counts" else matrices.mean(axis=0)
            ConfusionMatrixDisplay(values, display_labels=classes).plot(
                ax=axis, cmap="Blues", values_format=fmt, colorbar=False, xticks_rotation=30,
            )
            axis.set_title(title)
        fig.suptitle(f"{dataset} · {model} · {len(matching)} completed runs")
        fig.savefig(output / f"confusion_{dataset}_{model}.png", dpi=160)
        plt.close(fig)


def compare(results: Path, draws: int) -> None:
    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    coverage, runs, pairs, confusions, classes, failures = [], [], [], [], [], []
    for dataset, split_name in STUDY_SPLITS.items():
        path, digest = frozen_split(split_name)
        manifest = study_manifest(dataset)
        manifest["group"] = figshare_review_groups(manifest["patient_id"]) if dataset == "figshare" else manifest["group_id"]
        test_splits = pd.read_csv(path).query("split == 'test'")
        tag = "patient_reviewed" if dataset == "figshare" else "grouped"
        for fold, split in test_splits.groupby("fold"):
            test = manifest.loc[split["image_id"]]
            for seed in SEEDS:
                available = {}
                for model in MODELS:
                    model_tag = "cnn" if model == "custom_cnn" else model
                    run_id = f"{dataset}_{model_tag}_{tag}_s{seed}_f{fold}"
                    metrics_path = results / "metrics" / f"{run_id}.json"
                    predictions_path = results / "predictions" / f"{run_id}.csv"
                    key = dict(dataset=dataset, model=model, fold=fold, seed=seed)
                    ready = metrics_path.is_file() and predictions_path.is_file()
                    coverage.append({**key, "status": "complete" if ready else "missing"})
                    if not ready:
                        continue
                    meta = read_json(metrics_path)
                    if meta["split_sha256"] != digest or meta["run_id"] != run_id:
                        raise ValueError(f"Metrics do not match the planned run: {metrics_path}")
                    if meta.get("max_epochs", meta["config"]["training"]["max_epochs"]) != meta["config"]["training"]["max_epochs"]:
                        raise ValueError(f"Reduced-epoch run belongs in a separate results directory: {metrics_path}")
                    pred = load_predictions(predictions_path, meta, test)
                    available[model] = pred
                    metrics = meta["test_metrics"]
                    row = {**key, "device": meta["device"], **meta["model_stats"]}
                    row.update({name: value for name, value in metrics.items() if not isinstance(value, (list, dict))})
                    add_intervals(row, group_intervals(pred, len(meta["class_names"]), draws, seed))
                    runs.append(row)
                    classes.extend({**key, "class": label, **values} for label, values in metrics["per_class"].items())
                    confusions.append({
                        **key, "class_names": meta["class_names"], "counts": metrics["confusion_matrix_counts"],
                        "normalized": metrics["confusion_matrix_row_norm"],
                    })
                    errors = pred.loc[pred["true"] != pred["pred"]].nlargest(10, "confidence")
                    uncertain = pred.nsmallest(10, "confidence")
                    for kind, examples in (("confident_error", errors), ("lowest_confidence", uncertain)):
                        for image_id, example in examples.iterrows():
                            failures.append({
                                **key, "case": kind, "image_id": image_id, "group": example["group"],
                                "true": meta["class_names"][int(example["true"])],
                                "pred": meta["class_names"][int(example["pred"])], "confidence": example["confidence"],
                            })
                if {"custom_cnn", "resnet18"} <= available.keys():
                    paired = available["custom_cnn"].join(available["resnet18"]["pred"].rename("transfer"))
                    n_classes = sum(column.startswith("prob_") for column in paired.columns)
                    cnn_matrix = np.zeros((n_classes, n_classes), dtype=int)
                    transfer_matrix = np.zeros_like(cnn_matrix)
                    np.add.at(cnn_matrix, (paired["true"], paired["pred"]), 1)
                    np.add.at(transfer_matrix, (paired["true"], paired["transfer"]), 1)
                    delta = score_matrix(transfer_matrix) - score_matrix(cnn_matrix)
                    pair = dict(dataset=dataset, fold=fold, seed=seed, accuracy_delta=delta[0], macro_f1_delta=delta[1])
                    add_intervals(pair, group_intervals(paired, n_classes, draws, seed, ("pred", "transfer")), "delta_")
                    pairs.append(pair)

    pd.DataFrame(coverage).to_csv(tables / "transfer_coverage.csv", index=False)
    print(f"Completed {len(runs)}/{len(coverage)} planned runs.")
    if failures:
        failure_frame = pd.DataFrame(failures)
        failure_frame.to_csv(tables / "transfer_failure_cases.csv", index=False)
    if runs:
        frame = pd.DataFrame(runs)
        frame.to_csv(tables / "transfer_per_run.csv", index=False)
        metrics = ["accuracy", "macro_f1", "balanced_accuracy", "total_params", "checkpoint_size_mb", "inference_ms_batch1"]
        summary = frame.groupby(["dataset", "model", "device"])[metrics].agg(["mean", "std", "count"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary.to_csv(tables / "e04_performance_and_cost.csv")
        pd.DataFrame(classes).to_csv(tables / "transfer_per_class.csv", index=False)
        plot_confusions(figures, confusions)
    if pairs:
        paired = pd.DataFrame(pairs)
        paired.to_csv(tables / "e03_resnet18_paired.csv", index=False)
        summary = paired.groupby("dataset")[["accuracy_delta", "macro_f1_delta"]].agg(["mean", "std", "count"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary.to_csv(tables / "e03_resnet18_summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    compare(resolve_path(args.results), args.draws)


if __name__ == "__main__":
    main()
