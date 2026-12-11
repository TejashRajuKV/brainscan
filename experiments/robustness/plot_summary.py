"""Plot the published E08 macro-F1 changes from the across-run CSV."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"cnn": "Custom CNN", "resnet18": "ResNet18", "mobilenetv2": "MobileNetV2"}
DATASETS = {"figshare": "Figshare", "kaggle": "Kaggle"}


def plot_summary(source: Path, destination: Path) -> None:
    rows = pd.read_csv(source).query("method != 'clean'")
    methods = sorted(rows["method"].unique())
    figure, axes = plt.subplots(len(DATASETS), len(methods), figsize=(15, 6), sharey=True,
                               sharex=True, layout="constrained", squeeze=False)
    for (dataset, label), row_axes in zip(DATASETS.items(), axes):
        for method, axis in zip(methods, row_axes):
            subset = rows[(rows["dataset"] == dataset) & (rows["method"] == method)]
            for model, model_label in MODELS.items():
                run = subset[subset["model"] == model].sort_values("severity")
                if run.empty:
                    continue
                axis.plot([0, *run["severity"]], [0, *(100 * run["macro_f1_delta_mean"])],
                          marker="o", markersize=3, label=model_label)
            axis.axhline(0, color="gray", linewidth=0.7)
            method_label = "JPEG" if method == "jpeg" else method.replace("_", " ").capitalize()
            axis.set_title(f"{label} · {method_label}")
            axis.set_xticks(range(int(rows["severity"].max()) + 1))
            axis.grid(axis="y", alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Severity (0 = clean)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(MODELS), frameon=False)
    figure.suptitle("E08 robustness across runs")
    figure.supylabel("Mean macro-F1 change (percentage points)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/tables/e08_robustness_across_runs.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/figures/e08_robustness_across_runs.png"))
    args = parser.parse_args()
    plot_summary(args.source, args.output)
