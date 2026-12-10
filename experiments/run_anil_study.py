"""Train, evaluate, and summarize Anil's transfer-learning experiments."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split
from src.utils.config import resolve_path
from src.utils.io import read_json, sha256_file


def run_module(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)


def current_output(directory: Path, files: tuple[str, ...], checkpoint_hash: str) -> bool:
    metadata = directory / "run.json"
    return (
        metadata.is_file() and read_json(metadata).get("checkpoint_sha256") == checkpoint_hash
        and all((directory / name).is_file() for name in files)
    )


def summarize_checks(results: Path, models: list[str]) -> None:
    """Aggregate per-checkpoint analyses with explicit coverage counts."""
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    masks, robustness, coverage = [], [], []
    for dataset, split_name in STUDY_SPLITS.items():
        path, split_hash = frozen_split(split_name)
        tag = "patient_reviewed" if dataset == "figshare" else "grouped"
        for fold in sorted(pd.read_csv(path)["fold"].unique()):
            for seed in SEEDS:
                for model in models:
                    run_id = f"{dataset}_{model}_{tag}_s{seed}_f{fold}"
                    stem = f"{run_id}_best"
                    record = dict(dataset=dataset, model=model, fold=fold, seed=seed)
                    metrics = results / "metrics" / f"{run_id}.json"
                    trained = read_json(metrics) if metrics.is_file() else {}
                    row = dict(**record, e07=False, e08=False)
                    for analysis, file, output, key in (
                        ("explainability", "mask_summary.csv", masks, "e07"),
                        ("robustness", "robustness.csv", robustness, "e08"),
                    ):
                        if analysis == "explainability" and dataset != "figshare":
                            row[key] = "no_tumour_masks"
                            continue
                        directory = results / analysis / stem
                        if not (directory / file).is_file() or not (directory / "run.json").is_file():
                            continue
                        metadata = read_json(directory / "run.json")
                        if (
                            metadata.get("split_sha256") != split_hash
                            or metadata.get("checkpoint_sha256") != trained.get("checkpoint_sha256")
                        ):
                            continue
                        if analysis == "explainability":
                            frame = pd.read_csv(directory / file, header=[0, 1], index_col=0)
                            frame = frame.xs("mean", axis=1, level=1).reset_index()
                            frame.columns.name = None
                            frame = frame.rename(columns={frame.columns[0]: "method"})
                        else:
                            frame = pd.read_csv(directory / file)
                        output.append(frame.assign(**record))
                        row[key] = True
                    coverage.append(row)

    pd.DataFrame(coverage).to_csv(tables / "heldout_analysis_coverage.csv", index=False)
    for frames, prefix, keys, metrics in (
        (masks, "e07_mask", ["dataset", "model", "method"], ["energy_inside", "iou", "pointing_hit"]),
        (
            robustness, "e08_robustness", ["dataset", "model", "method", "severity", "strength"],
            ["macro_f1", "macro_f1_delta", "accuracy"],
        ),
    ):
        if frames:
            per_run = pd.concat(frames, ignore_index=True)
            per_run.to_csv(tables / f"{prefix}_per_run.csv", index=False)
            summary = per_run.groupby(keys)[metrics].agg(["mean", "std", "count"])
            summary.columns = ["_".join(column) for column in summary.columns]
            summary.to_csv(tables / f"{prefix}_across_runs.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results", default="results")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--dataset", choices=STUDY_SPLITS, action="append")
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    args = parser.parse_args()
    models = ["resnet18", "mobilenetv2", "cnn"]
    results = resolve_path(args.results)
    checkpoints = resolve_path(args.checkpoints)

    # Process the fold 0, seed 42 comparisons first, and finish the full design next.
    targets = []
    for dataset in args.dataset or STUDY_SPLITS:
        path, _ = frozen_split(STUDY_SPLITS[dataset])
        available = sorted({int(fold) for fold in pd.read_csv(path)["fold"]})
        if args.fold and not set(args.fold).issubset(available):
            parser.error(f"Valid folds for {dataset}: {available}")
        targets.extend((dataset, fold, seed) for fold in args.fold or available for seed in args.seed or SEEDS)
    targets.sort(key=lambda item: (item[1] != 0 or item[2] != 42, item[1], item[2]))

    for dataset, fold, seed in targets:
        tag = "patient_reviewed" if dataset == "figshare" else "grouped"
        for model in models:
            run_module(
                "experiments.run_transfer", "--run", "--dataset", dataset, "--model", model,
                "--fold", str(fold), "--seed", str(seed), "--device", args.device,
                "--results", str(results), "--checkpoints", str(checkpoints),
            )
        run_module("src.evaluation.compare", "--results", str(results))
        for model in models:
            checkpoint = checkpoints / f"{dataset}_{model}_{tag}_s{seed}_f{fold}_best.pt"
            digest = sha256_file(checkpoint)
            output = results / "explainability" / checkpoint.stem
            required = ("predictions.csv", "examples.csv") if fold == 0 and seed == 42 else ("predictions.csv",)
            if dataset == "figshare":
                required += ("mask_summary.csv",)
            if not current_output(output, required, digest):
                run_module(
                    "experiments.run_explainability", str(checkpoint), "--device", args.device,
                    "--output", str(output), "--examples-per-class", "1" if fold == 0 and seed == 42 else "0",
                )
            output = results / "robustness" / checkpoint.stem
            if not current_output(output, ("robustness.csv", "robustness.png"), digest):
                run_module(
                    "experiments.robustness.run_e08", str(checkpoint), "--device", args.device,
                    "--output", str(output),
                )
            summarize_checks(results, models)
    print("Selected training, paired comparisons, explainability, and robustness analyses finished.")


if __name__ == "__main__":
    main()
