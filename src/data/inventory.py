"""Inventory Kaggle raw brain MRI folders into a unified manifest and dataset card."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, cast

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils.config import get_env_metadata, get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, sha256_file, write_json


def compute_image_hashes_and_stats(
    pil_gray_u8: Image.Image,
    hash_resize: int = 256,
) -> dict[str, Any]:
    """Compute decoded 256x256 SHA-256, upright & flip/rot180 pHash, dHash, and border statistics."""
    resized = pil_gray_u8.resize((hash_resize, hash_resize), Image.Resampling.BILINEAR)
    arr_256 = np.asarray(resized, dtype=np.uint8)
    decoded_sha256 = hashlib.sha256(arr_256.tobytes()).hexdigest()
    phash_hex = str(imagehash.phash(resized))
    phash_hflip_hex = str(imagehash.phash(resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    phash_vflip_hex = str(imagehash.phash(resized.transpose(Image.Transpose.FLIP_TOP_BOTTOM)))
    phash_rot180_hex = str(imagehash.phash(resized.transpose(Image.Transpose.ROTATE_180)))
    dhash_hex = str(imagehash.dhash(resized))

    arr_orig = np.asarray(pil_gray_u8, dtype=np.float32)
    h, w = arr_orig.shape
    border_w = max(1, min(h, w) // 16)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_w, :] = True
    border_mask[-border_w:, :] = True
    border_mask[:, :border_w] = True
    border_mask[:, -border_w:] = True
    border_vals = arr_orig[border_mask]

    return {
        "decoded_sha256": decoded_sha256,
        "phash": phash_hex,
        "phash_hflip": phash_hflip_hex,
        "phash_vflip": phash_vflip_hex,
        "phash_rot180": phash_rot180_hex,
        "dhash": dhash_hex,
        "pixel_mean": float(arr_orig.mean()),
        "pixel_std": float(arr_orig.std()),
        "pixel_min": float(arr_orig.min()),
        "pixel_max": float(arr_orig.max()),
        "border_mean": float(border_vals.mean()),
        "border_std": float(border_vals.std()),
    }


def evaluate_quality_flags(
    width: int,
    height: int,
    pixel_mean: float,
    pixel_std: float,
    qcfg: dict[str, Any],
) -> list[str]:
    """Flag zero-variance, extreme-size, or near-blank images."""
    flags: list[str] = []
    if pixel_std <= float(qcfg["zero_var_eps"]):
        flags.append("zero_variance")
    elif pixel_std < float(qcfg["near_blank_std_thresh"]) and pixel_mean < float(qcfg["near_blank_mean_thresh"]):
        flags.append("near_blank")
    min_sz = int(qcfg["min_size"])
    max_sz = int(qcfg["max_size"])
    if width < min_sz or height < min_sz or width > max_sz or height > max_sz:
        flags.append("extreme_size")
    return flags


def run_inventory(config_path: str | Path = "configs/audit.yaml") -> pd.DataFrame:
    """Inventory Kaggle Brain Tumor MRI folders; write manifest and dataset_card.json."""
    cfg = load_config(config_path)
    root = get_project_root()
    hash_resize = int(cfg["audit"]["hash_resize"])
    qcfg = cfg["audit"]["quality"]

    kag_classes = list(cfg["datasets"]["kaggle"]["classes"])
    kag_label_to_id = {c: i for i, c in enumerate(kag_classes)}

    manifest_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []

    kaggle_root = resolve_path(cfg["paths"]["raw_kaggle"], root)
    kaggle_files: list[tuple[str, str, Path]] = []
    for split_name in ["Training", "Testing"]:
        split_dir = kaggle_root / split_name
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing Kaggle split folder: {split_dir}")
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name.lower()
            if label not in kag_label_to_id:
                raise ValueError(f"Unexpected Kaggle class folder: {cls_dir}")
            for fp in sorted(cls_dir.iterdir()):
                if fp.is_file() and not fp.name.startswith("."):
                    kaggle_files.append((split_name, label, fp))

    for idx, (split_name, label, fp) in enumerate(tqdm(kaggle_files, desc="Inventory Kaggle")):
        rel_path = str(fp.relative_to(root))
        image_id = f"kaggle_{split_name.lower()}_{label}_{fp.stem}"
        file_sha = sha256_file(fp)
        file_size = fp.stat().st_size

        try:
            with Image.open(fp) as im:
                orig_mode = im.mode
                im.load()
                width, height = im.size
                pil_u8 = im.convert("L")
            metrics = compute_image_hashes_and_stats(pil_u8, hash_resize=hash_resize)
            flags = evaluate_quality_flags(width, height, metrics["pixel_mean"], metrics["pixel_std"], qcfg)
            is_corrupt = False
        except Exception:  # noqa: BLE001
            orig_mode = ""
            width, height = 0, 0
            metrics = {
                "decoded_sha256": "",
                "phash": "",
                "phash_hflip": "",
                "phash_vflip": "",
                "phash_rot180": "",
                "dhash": "",
                "pixel_mean": np.nan,
                "pixel_std": np.nan,
                "pixel_min": np.nan,
                "pixel_max": np.nan,
                "border_mean": np.nan,
                "border_std": np.nan,
            }
            flags = ["unreadable"]
            is_corrupt = True

        manifest_rows.append(
            {
                "image_id": image_id,
                "dataset": "kaggle",
                "path": rel_path,
                "label": label,
                "label_id": kag_label_to_id[label],
                "orig_split": split_name,
                "patient_id": "",
                "group_id": f"kaggle_tmp_{idx:05d}",
                "width": int(width),
                "height": int(height),
                "sha256": file_sha,
                "phash": metrics["phash"],
                "dhash": metrics["dhash"],
                "is_corrupt": is_corrupt,
                "mask_path": "",
            }
        )
        detail_rows.append(
            {
                "image_id": image_id,
                "dataset": "kaggle",
                "decoded_sha256": metrics["decoded_sha256"],
                "phash_hflip": metrics["phash_hflip"],
                "phash_vflip": metrics["phash_vflip"],
                "phash_rot180": metrics["phash_rot180"],
                "mode": orig_mode,
                "file_size": int(file_size),
                "quality_flags": ";".join(flags) if flags else "ok",
            }
        )
        stat_rows.append(
            {
                "image_id": image_id,
                "dataset": "kaggle",
                "label": label,
                "orig_split": split_name,
                "width": int(width),
                "height": int(height),
                "aspect_ratio": float(width / height) if height > 0 else np.nan,
                "file_size": int(file_size),
                "pixel_mean": metrics["pixel_mean"],
                "pixel_std": metrics["pixel_std"],
                "pixel_min": metrics["pixel_min"],
                "pixel_max": metrics["pixel_max"],
                "border_mean": metrics["border_mean"],
                "border_std": metrics["border_std"],
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    details_df = pd.DataFrame(detail_rows)
    stats_df = pd.DataFrame(stat_rows)

    assert manifest_df["image_id"].is_unique, "image_id must be globally unique!"

    manifest_out = resolve_path(cfg["audit"]["outputs"]["dataset_manifest"], root)
    details_out = resolve_path(cfg["audit"]["outputs"]["inventory_details"], root)
    stats_out = resolve_path(cfg["audit"]["outputs"]["image_stats"], root)
    card_out = resolve_path(cfg["audit"]["outputs"]["dataset_card"], root)
    ensure_dir(manifest_out.parent)

    manifest_df.to_csv(manifest_out, index=False)
    details_df.to_csv(details_out, index=False)
    stats_df.to_csv(stats_out, index=False)

    kag_df = cast(pd.DataFrame, manifest_df.loc[manifest_df["dataset"] == "kaggle"])
    kag_det = cast(pd.DataFrame, details_df.loc[details_df["dataset"] == "kaggle"])

    kag_train_counts = cast(pd.Series, kag_df.loc[kag_df["orig_split"] == "Training", "label"]).value_counts().to_dict()
    kag_test_counts = cast(pd.Series, kag_df.loc[kag_df["orig_split"] == "Testing", "label"]).value_counts().to_dict()

    dataset_card = {
        "disclaimer": cfg["project"]["disclaimer"],
        "environment": get_env_metadata(),
        "kaggle": {
            "source_folder": cfg["paths"]["raw_kaggle"],
            "version_verified": "v2 (7,200 images)",
            "licence": cfg["datasets"]["kaggle"]["licence"],
            "total_images": int(len(kag_df)),
            "expected_total_section3": int(cfg["datasets"]["kaggle"]["expected_total"]),
            "matches_expected_total": int(len(kag_df)) == int(cfg["datasets"]["kaggle"]["expected_total"]),
            "split_counts": {str(k): int(v) for k, v in cast(pd.Series, kag_df["orig_split"]).value_counts().to_dict().items()},
            "training_class_counts": {str(k): int(v) for k, v in kag_train_counts.items()},
            "testing_class_counts": {str(k): int(v) for k, v in kag_test_counts.items()},
            "label_to_id": kag_label_to_id,
            "corrupt_count": int(cast(pd.Series, kag_df["is_corrupt"]).sum()),
            "quality_flag_counts": {str(k): int(v) for k, v in cast(pd.Series, kag_det["quality_flags"]).value_counts().to_dict().items()},
            "image_modes": {str(k): int(v) for k, v in cast(pd.Series, kag_det["mode"]).value_counts().to_dict().items()},
            "unique_dimensions_count": int(kag_df.groupby(["width", "height"]).ngroups),
        },
    }
    write_json(dataset_card, card_out)

    print(f"Wrote manifest ({len(manifest_df)} rows) -> {manifest_out}")
    print(f"Wrote dataset card -> {card_out}")
    print("Kaggle Training counts:", dataset_card["kaggle"]["training_class_counts"])
    print("Kaggle Testing counts:", dataset_card["kaggle"]["testing_class_counts"])
    print("Quality flags (Kaggle):", dataset_card["kaggle"]["quality_flag_counts"])
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory Kaggle brain MRI dataset into manifest.")
    parser.add_argument("--config", default="configs/audit.yaml", help="Path to audit config YAML.")
    args = parser.parse_args()
    run_inventory(args.config)


if __name__ == "__main__":
    main()
