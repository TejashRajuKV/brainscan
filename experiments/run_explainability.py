"""Run E07 Grad-CAM mask evaluation and save examples with occlusion maps."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.evaluation.study import MANIFESTS, frozen_split, load_study_checkpoint, study_manifest
from src.explainability.attribution import gradcam, mask_scores, occlusion, resize_heatmaps
from src.models.classifiers import cam_layer
from src.training.train_cnn import select_device
from src.utils.config import resolve_path
from src.utils.io import sha256_file, write_json


def save_example(path: Path, image, heat, impact, mask, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3), layout="constrained")
    for axis, name in zip(axes, ("MRI slice", "Grad-CAM", "Occlusion")):
        axis.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        axis.set_title(name)
        axis.axis("off")
    axes[1].imshow(heat, cmap="magma", vmin=0, vmax=1, alpha=np.asarray(heat) * 0.7)
    if mask is not None:
        axes[1].contour(mask, levels=[0.5], colors=["cyan"], linewidths=0.7)
    limit = max(float(impact.abs().max()), 1e-6)
    overlay = axes[2].imshow(impact, cmap="coolwarm", vmin=-limit, vmax=limit, alpha=0.65)
    fig.colorbar(overlay, ax=axes[2], fraction=0.047, label="Probability drop")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_error_audit(output: Path, metadata: dict, manifest: pd.DataFrame,
                      predictions: pd.DataFrame, examples: pd.DataFrame) -> None:
    error_ids = set(examples.loc[examples["case"] == "error", "image_id"])
    if not error_ids:
        return
    split, _ = frozen_split(metadata["split_file"])
    assignments = pd.read_csv(split)
    train_ids = assignments.loc[(assignments["fold"] == metadata["fold"]) & (assignments["split"] == "train"), "image_id"]
    train_hashes = [int(value, 16) for value in manifest.loc[train_ids, "phash"]]
    conflicts = pd.read_csv(MANIFESTS / "label_conflicts.csv")
    flagged = set(conflicts["image_ids"].str.split("|", regex=False).explode())
    rows = []
    for row in predictions.loc[predictions["image_id"].isin(error_ids)].to_dict("records"):
        image_id = row["image_id"]
        query = int(manifest.at[image_id, "phash"], 16)
        distances = [(query ^ candidate).bit_count() for candidate in train_hashes]
        rows.append({
            **row, "min_train_phash_distance": min(distances),
            "train_candidate_count_t4": sum(distance <= 4 for distance in distances),
            "audit_conflict_flag": image_id in flagged,
        })
    pd.DataFrame(rows).to_csv(output / "error_audit.csv", index=False)


def explain(
    checkpoint: Path, output: Path, device: torch.device, batch_size: int, examples: int,
    *, cache_dir: Path | None = None, data_root: Path | None = None,
) -> None:
    study = load_study_checkpoint(checkpoint, device, cache_dir=cache_dir)
    classes = study.metadata["class_names"]
    get_mask = study.metadata["dataset"] == "figshare"
    manifest = study_manifest(study.metadata["dataset"])
    rng = torch.Generator().manual_seed(study.metadata["seed"])
    output.mkdir(parents=True, exist_ok=True)
    predictions, scores = [], []

    for images, labels, image_ids in DataLoader(study.test, batch_size=batch_size):
        normalized = torch.stack([study.normalize(image) for image in images]).to(device)
        heatmaps, probabilities, resolution = gradcam(study.model, cam_layer(study.model), normalized)
        if get_mask:
            baseline = resize_heatmaps(torch.rand((len(images), *resolution), generator=rng), images.shape[-2:])
            coords = torch.linspace(-1, 1, steps=101)
            center = torch.exp(-4 * (coords[:, None].square() + coords[None, :].square()))
            center = resize_heatmaps(center[None], images.shape[-2:])[0]

        for image_id, label, probs, heat, index in zip(image_ids, labels, probabilities, heatmaps, range(len(images))):
            confidence, prediction = probs.max(dim=0)
            entry = {
                "image_id": image_id, "true": classes[label], "pred": classes[prediction],
                "confidence": float(confidence), "correct": bool(label == prediction),
            }
            predictions.append(entry)
            if get_mask:
                mask = read_mask(manifest.at[image_id, "mask_path"], heat.shape, data_root)
                for method, attribution in (("gradcam", heat), ("random", baseline[index]), ("center", center)):
                    scores.append({**entry, "method": method, **mask_scores(attribution, mask)})

    preds = pd.DataFrame(predictions)
    preds.to_csv(output / "predictions.csv", index=False)
    preds.loc[~preds["correct"]].groupby(["true", "pred"]).size().rename("errors").to_csv(
        output / "confusion_pairs.csv",
    )
    if scores:
        frame = pd.DataFrame(scores)
        frame.to_csv(output / "mask_scores.csv", index=False)
        metrics = ["energy_inside", "iou", "pointing_hit"]
        frame.groupby("method")[metrics].agg(["mean", "count"]).to_csv(output / "mask_summary.csv")
        frame.groupby(["method", "true", "correct"])[metrics].agg(["mean", "count"]).to_csv(output / "mask_by_class.csv")

    indices = {image_id: index for index, image_id in enumerate(study.test.image_ids)}
    plots = []
    for label, group in preds.groupby("true"):
        selections = {
            "correct": group.loc[group["correct"]].nlargest(examples, "confidence"),
            "error": group.loc[~group["correct"]].nlargest(examples, "confidence"),
            "low_confidence": group.nsmallest(examples, "confidence"),
        }
        for kind, selected in selections.items():
            for row in selected.itertuples():
                image, _, _ = study.test[indices[row.image_id]]
                heat, _, _ = gradcam(study.model, cam_layer(study.model), study.normalize(image)[None].to(device))
                impact = occlusion(study.model, image, study.normalize, classes.index(row.pred), device)
                mask = read_mask(manifest.at[row.image_id, "mask_path"], heat[0].shape, data_root) if get_mask else None
                filename = f"{label}_{kind}_{row.image_id}.png"
                save_example(output / filename, image, heat[0], impact, mask,
                             f"{kind.replace('_', ' ')} · {row.true} → {row.pred} · {row.confidence:.2f}")
                plots.append({"image_id": row.image_id, "case": kind, "figure": filename})
    if plots:
        examples_table = pd.DataFrame(plots)
        examples_table.to_csv(output / "examples.csv", index=False)
        write_error_audit(output, study.metadata, manifest, preds, examples_table)
    write_json({
        "split_file": study.metadata["split_file"],
        "checkpoint_sha256": sha256_file(checkpoint), "split_sha256": study.metadata["split_sha256"],
        "dataset": study.metadata["dataset"], "fold": study.metadata["fold"], "seed": study.metadata["seed"],
        "model": study.metadata["config"]["model"]["name"],
    }, output / "run.json")
    print(f"Explained {len(preds)} held-out images. Outputs: {output}")


def read_mask(path: str, shape: tuple[int, int], data_root: Path | None = None) -> torch.Tensor:
    with Image.open(resolve_path(path, data_root)) as mask:
        resized = mask.convert("L").resize((shape[1], shape[0]), Image.Resampling.NEAREST)
        return torch.from_numpy(np.asarray(resized) > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-class", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--data-root", type=Path, help="Resolve relative source mask paths against this directory.")
    args = parser.parse_args()
    checkpoint = resolve_path(args.checkpoint)
    if args.batch_size < 1 or args.examples_per_class < 0:
        parser.error("Batch size must be positive and example count nonnegative")
    output = resolve_path(args.output or f"results/explainability/{checkpoint.stem}")
    explain(checkpoint, output, select_device(args.device), args.batch_size, args.examples_per_class,
            cache_dir=args.cache_dir, data_root=args.data_root)


if __name__ == "__main__":
    main()
