"""Run the matched E03 and E04 training jobs on the frozen study splits."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split, study_manifest
from src.training.train_cnn import _derive_split_tag, train_and_evaluate
from src.utils.config import load_config, resolve_path
from src.utils.io import read_json, sha256_file

MODELS = ("cnn", "resnet18", "mobilenetv2")


def check_images(dataset: str, config: dict) -> None:
    cache = resolve_path(config["paths"]["cache_224"]) / dataset
    manifest = study_manifest(dataset)
    missing = [
        path for image_id, path in manifest["path"].items()
        if not resolve_path(path).is_file() and not (cache / f"{image_id}.npy").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {dataset} images missing. First: {missing[0]}")


def completed(results: Path, checkpoints: Path, run_id: str, digest: str, config: dict) -> bool:
    metrics = results / "metrics" / f"{run_id}.json"
    predictions = results / "predictions" / f"{run_id}.csv"
    checkpoint = checkpoints / f"{run_id}_best.pt"
    if not all(path.is_file() for path in (metrics, predictions, checkpoint)):
        return False
    saved = read_json(metrics)
    checkpoint_digest = saved.get("checkpoint_sha256")
    return (
        saved.get("run_id") == run_id and saved.get("split_sha256") == digest
        and saved.get("config") == json.loads(json.dumps(config))
        and saved.get("max_epochs", config["training"]["max_epochs"]) == config["training"]["max_epochs"]
        and saved.get("predictions_sha256") == sha256_file(predictions)
        and (checkpoint_digest is None or checkpoint_digest == sha256_file(checkpoint))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=STUDY_SPLITS, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results", default="results")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--run", action="store_true", help="Execute the plan; otherwise print it.")
    args = parser.parse_args()

    for dataset in args.dataset or STUDY_SPLITS:
        split, digest = frozen_split(STUDY_SPLITS[dataset])
        folds = sorted(int(fold) for fold in pd.read_csv(split)["fold"].unique())
        if args.fold and not set(args.fold).issubset(folds):
            parser.error(f"Valid folds for {dataset}: {folds}")
        for model in args.model or MODELS[1:]:
            config_path = f"configs/{model}.yaml"
            config = load_config(config_path)
            if args.run:
                check_images(dataset, config)
            for fold in args.fold or folds:
                for seed in args.seed or SEEDS:
                    run_id = f"{dataset}_{model}_{_derive_split_tag(split)}_s{seed}_f{fold}"
                    print(run_id, flush=True)
                    if args.run and not completed(
                        resolve_path(args.results), resolve_path(args.checkpoints), run_id, digest, config,
                    ):
                        train_and_evaluate(
                            config_path=config_path, dataset_name=dataset, split_file=split, fold=fold, seed=seed,
                            out_dir=args.results, checkpoint_dir=args.checkpoints, device_arg=args.device,
                            resume_training=True,
                        )


if __name__ == "__main__":
    main()
