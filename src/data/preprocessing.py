"""Preprocessing, resizing cache, training-only normalization stats, and transforms."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T
from tqdm import tqdm

from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json, write_json

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_grayscale_01(
    path: str | Path,
    dataset: str,
    percentile: float = 99.5,
) -> np.ndarray:
    """Load an image as float32 grayscale in [0, 1] without fitting on val/test."""
    with Image.open(path) as im:
        arr = np.asarray(im)

    if dataset == "figshare" and arr.dtype == np.uint16:
        arr_f = arr.astype(np.float32)
        p = float(np.percentile(arr_f, percentile))
        if p <= 0.0:
            max_v = float(arr_f.max())
            p = max_v if max_v > 0.0 else 1.0
        return np.clip(arr_f / p, 0.0, 1.0).astype(np.float32)

    if arr.ndim == 3:
        with Image.open(path) as im:
            arr_l = np.asarray(im.convert("L"), dtype=np.float32)
    else:
        arr_l = arr.astype(np.float32)

    if arr_l.max() > 1.0:
        arr_l = arr_l / 255.0
    return np.clip(arr_l, 0.0, 1.0).astype(np.float32)


def resize_224(img_01: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Bilinear resize of a float32 [0, 1] grayscale array to (image_size, image_size)."""
    pil = Image.fromarray(img_01, mode="F")
    resized = pil.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def cache_processed_images(
    config_path: str | Path = "configs/cnn.yaml",
    force: bool = False,
) -> int:
    """Cache all non-corrupt resized 224x224 [0,1] images as float16 .npy files."""
    cfg = load_config(config_path)
    root = get_project_root()
    image_size = int(cfg["preprocessing"]["image_size"])
    pct = float(cfg["preprocessing"]["figshare_percentile"])

    manifest_path = resolve_path(cfg["paths"]["manifests_dir"], root) / "dataset_manifest.csv"
    manifest_df = pd.read_csv(manifest_path, dtype={"patient_id": str})
    valid = cast(pd.DataFrame, manifest_df.loc[~manifest_df["is_corrupt"]].copy())

    cache_root = resolve_path(cfg["paths"]["cache_224"], root)
    written = 0
    for row in tqdm(valid.to_dict(orient="records"), total=len(valid), desc="Caching 224x224 .npy"):
        out_dir = ensure_dir(cache_root / str(row["dataset"]))
        out_file = out_dir / f"{row['image_id']}.npy"
        if out_file.exists() and not force:
            continue
        img_01 = load_grayscale_01(resolve_path(str(row["path"]), root), str(row["dataset"]), percentile=pct)
        arr_224 = resize_224(img_01, image_size=image_size)
        np.save(out_file, arr_224.astype(np.float16))
        written += 1

    print(f"Cache ready in {cache_root} ({len(valid)} total images, {written} newly written)")
    return written


def compute_train_mean_std(
    manifest_df: pd.DataFrame,
    split_df: pd.DataFrame,
    fold: int = 0,
    cache_dir: Path | None = None,
    root: Path | None = None,
    percentile: float = 99.5,
    image_size: int = 224,
) -> tuple[float, float]:
    """Compute pixel mean and std strictly from training-split images only."""
    root = root or get_project_root()
    train_ids = set(split_df[(split_df["fold"] == fold) & (split_df["split"] == "train")]["image_id"])
    if not train_ids:
        raise ValueError(f"No training images found for fold={fold}")

    train_rows = cast(pd.DataFrame, manifest_df.loc[cast(pd.Series, manifest_df["image_id"]).isin(list(train_ids))])
    total_sum = 0.0
    total_sq = 0.0
    total_pixels = 0

    for row in train_rows.to_dict(orient="records"):
        ds_name = str(row["dataset"])
        img_id = str(row["image_id"])
        raw_path = str(row["path"])
        if cache_dir is not None:
            npy_path = cache_dir / ds_name / f"{img_id}.npy"
            if npy_path.exists():
                arr = np.load(npy_path).astype(np.float64)
            else:
                arr = resize_224(load_grayscale_01(resolve_path(raw_path, root), ds_name, percentile), image_size).astype(np.float64)
        else:
            arr = resize_224(load_grayscale_01(resolve_path(raw_path, root), ds_name, percentile), image_size).astype(np.float64)

        total_sum += float(arr.sum())
        total_sq += float(np.square(arr).sum())
        total_pixels += int(arr.size)

    mean = total_sum / total_pixels
    var = max(0.0, (total_sq / total_pixels) - (mean * mean))
    std = float(np.sqrt(var)) if var > 0 else 1e-6
    return float(mean), float(std)


def get_or_compute_norm_stats(
    split_file: str | Path,
    fold: int,
    config_path: str | Path = "configs/cnn.yaml",
) -> tuple[float, float]:
    """Load or compute training-set grayscale mean/std for a specific split file and fold."""
    cfg = load_config(config_path)
    root = get_project_root()
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
    stats_file = manifests_dir / "norm_stats.json"

    split_path = resolve_path(split_file, root)
    key = f"{split_path.name}::fold_{fold}"
    all_stats: dict[str, Any] = read_json(stats_file) if stats_file.exists() else {}
    if key in all_stats:
        entry = all_stats[key]
        return float(entry["mean"]), float(entry["std"])

    manifest_df = pd.read_csv(manifests_dir / "dataset_manifest.csv", dtype={"patient_id": str})
    split_df = pd.read_csv(split_path)
    cache_dir = resolve_path(cfg["paths"]["cache_224"], root)
    mean, std = compute_train_mean_std(
        manifest_df=manifest_df,
        split_df=split_df,
        fold=fold,
        cache_dir=cache_dir if cache_dir.exists() else None,
        root=root,
        percentile=float(cfg["preprocessing"]["figshare_percentile"]),
        image_size=int(cfg["preprocessing"]["image_size"]),
    )
    all_stats[key] = {
        "mean": mean,
        "std": std,
        "split_file": split_path.name,
        "fold": int(fold),
        "computed_on": "train_only",
    }
    write_json(all_stats, stats_file)
    return mean, std


def build_transforms(
    split: str,
    in_channels: int = 1,
    mean: float | None = 0.2,
    std: float | None = 0.2,
) -> T.Compose:
    """Build deterministic val/test transforms or training-only geometric/intensity transforms.

    Expects a float32 torch.Tensor of shape (1, H, W) in [0, 1].
    """
    steps: list[Any] = []
    if split == "train":
        steps.extend(
            [
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    elif split not in ("val", "test"):
        raise ValueError(f"Unknown split '{split}'; expected 'train', 'val', or 'test'.")

    if in_channels == 1:
        if mean is None or std is None:
            raise ValueError("Grayscale normalization requires a training mean and standard deviation")
        steps.append(T.Normalize(mean=[mean], std=[std]))
    elif in_channels == 3:
        steps.append(T.Lambda(lambda x: x.repeat(3, 1, 1)))
        steps.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    else:
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 1 or 3.")

    return T.Compose(steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache 224x224 images and precompute train-only norm stats.")
    parser.add_argument("--config", default="configs/cnn.yaml", help="Path to config YAML.")
    parser.add_argument("--force", action="store_true", help="Rebuild cached .npy files.")
    args = parser.parse_args()

    cache_processed_images(args.config, force=args.force)
    cfg = load_config(args.config)
    root = get_project_root()
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)

    split_specs = [
        ("splits_figshare_patient.csv", [0, 1, 2, 3, 4]),
        ("splits_figshare_patient_demo.csv", [0]),
        ("splits_figshare_imagelevel.csv", [0, 1, 2, 3, 4]),
        ("splits_figshare_imagelevel_demo.csv", [0]),
        ("splits_kaggle_grouped.csv", [0]),
        ("splits_kaggle_imagelevel.csv", [0]),
        ("splits_kaggle_official.csv", [0]),
    ]
    for fname, folds in split_specs:
        sp_path = manifests_dir / fname
        if sp_path.exists():
            for f in folds:
                m, s = get_or_compute_norm_stats(sp_path, fold=f, config_path=args.config)
                print(f"  norm_stats {fname} fold={f}: mean={m:.5f}, std={s:.5f}")


if __name__ == "__main__":
    main()
