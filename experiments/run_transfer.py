"""Run the matched E03 and E04 training jobs on the frozen study splits."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split, study_manifest
from src.training.train_cnn import _derive_split_tag, train_and_evaluate
from src.utils.config import load_config, resolve_path
from src.utils.io import read_json, sha256_file

MODELS = ("cnn", "resnet18", "mobilenetv2", "efficientnet_b0")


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


def claim_run(directory: Path, run_id: str, worker: str) -> bool:
    """Allow one worker to own a run. The same worker can resume its checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / run_id
    try:
        with os.fdopen(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "w") as stream:
            stream.write(worker)
    except FileExistsError:
        return marker.read_text() == worker
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=STUDY_SPLITS, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results", default="results")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--config", type=Path, help="Override the config for a single explicitly selected model.")
    parser.add_argument("--figshare-imagelevel", action="store_true", help="Run the frozen Figshare image-level control.")
    parser.add_argument("--exclude-run", action="append", default=[], metavar="RUN_ID",
                        help="Leave a run being handled by a separate worker out of this batch.")
    parser.add_argument("--claim-dir", type=Path, help="Share run reservations with another worker.")
    parser.add_argument("--worker", help="Worker name used to reserve and resume runs.")
    parser.add_argument("--run", action="store_true", help="Execute the plan; otherwise print it.")
    args = parser.parse_args()
    if args.config and len(args.model or []) != 1:
        parser.error("--config requires exactly one --model.")
    if args.figshare_imagelevel and args.dataset != ["figshare"]:
        parser.error("--figshare-imagelevel requires --dataset figshare.")
    if bool(args.claim_dir) != bool(args.worker):
        parser.error("--claim-dir and --worker must be provided together.")

    for dataset in args.dataset or STUDY_SPLITS:
        split_name = "splits_figshare_imagelevel.csv" if args.figshare_imagelevel else STUDY_SPLITS[dataset]
        split, digest = frozen_split(split_name)
        folds = sorted(int(fold) for fold in pd.read_csv(split)["fold"].unique())
        if args.fold and not set(args.fold).issubset(folds):
            parser.error(f"Valid folds for {dataset}: {folds}")
        for model in args.model or ("resnet18", "mobilenetv2"):
            config_path = args.config or f"configs/{model}.yaml"
            config = load_config(config_path)
            if config["model"]["name"] != model:
                parser.error(f"Config does not describe the selected model: {model}.")
            if args.run:
                check_images(dataset, config)
            for fold in args.fold or folds:
                for seed in args.seed or SEEDS:
                    run_id = f"{dataset}_{model}_{_derive_split_tag(split)}_s{seed}_f{fold}"
                    if run_id in args.exclude_run:
                        print(f"Reserved for another worker: {run_id}", flush=True)
                        continue
                    print(run_id, flush=True)
                    if args.run and not completed(
                        resolve_path(args.results), resolve_path(args.checkpoints), run_id, digest, config,
                    ):
                        if args.claim_dir and not claim_run(resolve_path(args.claim_dir), run_id, args.worker):
                            print(f"Reserved for another worker: {run_id}", flush=True)
                            continue
                        train_and_evaluate(
                            config_path=config_path, dataset_name=dataset, split_file=split, fold=fold, seed=seed,
                            out_dir=args.results, checkpoint_dir=args.checkpoints, device_arg=args.device,
                            resume_training=True,
                        )


if __name__ == "__main__":
    main()
