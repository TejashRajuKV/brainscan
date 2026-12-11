"""Matched Figshare initialization, crop and intensity ablations, plus demo transfer models."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml

from experiments.leakage.run_e05_cnn import _read_completed_run
from experiments.run_calibration import run as calibrate
from src.data.preprocessing import load_grayscale_01, resize_224
from src.data.splitting import figshare_review_groups
from src.evaluation.compare import add_intervals, group_intervals, load_predictions
from src.evaluation.study import STUDY_SPLITS, frozen_split, study_manifest
from src.training.train_cnn import select_device, train_and_evaluate
from src.utils.config import load_config
from src.utils.io import ensure_dir, read_json, sha256_file

VARIANTS = {
    "resnet18_pretrained": ("resnet18", True, 0.0, 99.5),
    "mobilenetv2_pretrained": ("mobilenetv2", True, 0.0, 99.5),
    "resnet18_random_init": ("resnet18", False, 0.0, 99.5),
    "resnet18_margin_crop": ("resnet18", True, 0.05, 99.5),
    "resnet18_max_scale": ("resnet18", True, 0.0, 100.0),
    "cnn_matched_budget": ("cnn", False, 0.0, 99.5),
}


def variant_cache(directory: Path, source: Path, margin: float, percentile: float) -> Path:
    output = ensure_dir(directory / "cache_224" / "figshare")
    for image_id, row in study_manifest("figshare").iterrows():
        target = output / f"{image_id}.npy"
        if target.is_file():
            continue
        image = load_grayscale_01(source / row.path, "figshare", percentile)
        if margin:
            y, x = (int(n * margin) for n in image.shape)
            image = image[y:image.shape[0] - y, x:image.shape[1] - x]
        pending = target.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.save(stream, resize_224(image).astype(np.float16))
        pending.replace(target)
    return output.parent


def summarize_paired(work: Path, results: Path, rows: pd.DataFrame) -> None:
    """Compare each ResNet18 intervention on the same held-out patient groups."""
    split_path, digest = frozen_split(STUDY_SPLITS["figshare"])
    assignments = pd.read_csv(split_path)
    manifest = study_manifest("figshare")
    manifest["group"] = figshare_review_groups(manifest.patient_id)
    paired_rows = []
    variants = ("resnet18_random_init", "resnet18_margin_crop", "resnet18_max_scale")
    for (fold, seed, epochs), group in rows.groupby(["fold", "seed", "max_epochs"]):
        group = group.set_index("variant")
        if "resnet18_pretrained" not in group.index:
            continue
        test = manifest.loc[assignments.loc[
            (assignments.fold == fold) & (assignments.split == "test"), "image_id"
        ]]
        run_id = f"figshare_resnet18_patient_reviewed_s{seed}_f{fold}"

        def predictions(name: str) -> pd.DataFrame:
            directory = work / name / f"epochs_{epochs}"
            receipt = read_json(directory / "metrics" / f"{run_id}.json")
            if receipt["split_sha256"] != digest or receipt["predictions_sha256"] != group.at[name, "predictions_sha256"]:
                raise ValueError(f"Receipt does not match the ablation table for {name}")
            return load_predictions(directory / "predictions" / f"{run_id}.csv", receipt, test)

        reference = predictions("resnet18_pretrained")
        for name in variants:
            if name not in group.index:
                continue
            frame = reference.join(predictions(name)["pred"].rename("variant_pred"))
            row = {"variant": name, "fold": fold, "seed": seed, "max_epochs": epochs, "n_test": len(frame)}
            for metric in ("accuracy", "macro_f1"):
                row[f"delta_{metric}"] = group.at[name, metric] - group.at["resnet18_pretrained", metric]
            class_count = sum(column.startswith("prob_") for column in reference)
            add_intervals(row, group_intervals(frame, class_count, 1000, seed, ("pred", "variant_pred")), "delta_")
            paired_rows.append(row)
    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(results / "review_ablation_paired.csv", index=False)


def run(args) -> None:
    split, digest = frozen_split(STUDY_SPLITS["figshare"])
    work = ensure_dir(args.work)
    results = ensure_dir(args.output / "tables")
    table_path = results / "review_training_ablations.csv"
    initial = pd.read_csv(table_path).to_dict("records") if table_path.is_file() else []
    rows = {(row["variant"], row["fold"], row["seed"], row["max_epochs"]): row for row in initial}
    for name in args.variant or VARIANTS:
        model, pretrained, margin, percentile = VARIANTS[name]
        directory = ensure_dir(work / name / f"epochs_{args.epochs}")
        cache = variant_cache(directory, args.data_root, margin, percentile) if margin or percentile != 99.5 else args.cache_dir
        config = directory / "config.yaml"
        config.write_text(yaml.safe_dump({
            "base_config": f"configs/{model}.yaml",
            **({"model": {"weights": "IMAGENET1K_V2"}} if model == "mobilenetv2" else {}),
            "paths": {"cache_224": str(cache.resolve())},
            "training": {"pretrained": pretrained, "head_epochs": 0, "lr": 0.0003, "batch_size": 12},
            "preprocessing": {"figshare_percentile": percentile},
        }), encoding="utf-8")
        cfg = json.loads(json.dumps(load_config(config.resolve())))
        run_id = f"figshare_{model}_patient_reviewed_s{args.seed}_f{args.fold}"
        checkpoint_dir = directory / "checkpoints"
        checkpoint = checkpoint_dir / f"{run_id}_best.pt"
        metrics = _read_completed_run(directory, run_id, cfg, digest)
        if metrics is None or not checkpoint.exists() or sha256_file(checkpoint) != metrics["checkpoint_sha256"]:
            metrics = train_and_evaluate(
                config_path=config.resolve(), dataset_name="figshare", split_file=split, fold=args.fold,
                seed=args.seed, max_epochs_override=args.epochs, out_dir=directory.resolve(),
                checkpoint_dir=checkpoint_dir.resolve(), device_arg=args.device, resume_training=True,
            )
        compute = metrics.get("training_compute", {})
        key = (name, args.fold, args.seed, args.epochs)
        rows[key] = {
            "variant": name, "model": model, "fold": args.fold, "seed": args.seed,
            "split_sha256": digest, "checkpoint_sha256": metrics["checkpoint_sha256"],
            "predictions_sha256": metrics["predictions_sha256"],
            "pretrained": pretrained, "margin_fraction_per_edge": margin, "figshare_percentile": percentile,
            "initialization": cfg["model"]["weights"] if pretrained else "random",
            "max_epochs": args.epochs, "epochs_completed": len(metrics["history"]),
            "best_epoch": metrics["best_epoch"], "device": metrics["device"],
            "hardware": compute.get("hardware"), "train_validation_seconds": compute.get("elapsed_train_validation_seconds"),
            "accuracy": metrics["test_metrics"]["accuracy"], "macro_f1": metrics["test_metrics"]["macro_f1"],
        }
        pending = table_path.with_suffix(".tmp")
        pd.DataFrame(rows.values()).to_csv(pending, index=False)
        pending.replace(table_path)
        print(f"Verified {name}: {rows[key]}", flush=True)
        if name in ("resnet18_pretrained", "mobilenetv2_pretrained") and args.install_demo:
            destination = ensure_dir(args.install_demo) / f"figshare_{model}.pt"
            if not destination.exists():
                screen = args.install_demo / "figshare.image-screen.json"
                calibrate(checkpoint, args.output, select_device(args.device), cache,
                          screen if args.fold == 0 and screen.is_file() else None)
                shutil.copyfile(checkpoint.with_suffix(".calibration.json"), destination.with_suffix(".calibration.json"))
                pending_checkpoint = destination.with_suffix(".tmp")
                shutil.copyfile(checkpoint, pending_checkpoint)
                pending_checkpoint.replace(destination)
    summarize_paired(work, results, pd.DataFrame(rows.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--work", default=Path("data/raw/review-ablations"), type=Path)
    parser.add_argument("--output", default=Path("results"), type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=tuple(VARIANTS), action="append")
    parser.add_argument("--install-demo", type=Path)
    run(parser.parse_args())
