"""Inventory Figshare (converted PNGs) and Kaggle raw folders into a unified manifest."""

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


def figshare_uint16_to_uint8(arr_u16: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """Scale 16-bit Figshare grayscale array to [0, 255] uint8 via percentile clipping."""
    arr_f = arr_u16.astype(np.float32)
    p = float(np.percentile(arr_f, percentile))
    if p <= 0.0:
        max_v = float(arr_f.max())
        p = max_v if max_v > 0.0 else 1.0
    scaled = np.clip(arr_f / p, 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def compute_image_hashes_and_stats(
    pil_gray_u8: Image.Image,
    hash_resize: int = 256,
) -> dict[str, Any]:
    """Compute decoded 256x256 SHA-256, pHash, dHash, and intensity/border statistics."""
    resized = pil_gray_u8.resize((hash_resize, hash_resize), Image.Resampling.BILINEAR)
    arr_256 = np.asarray(resized, dtype=np.uint8)
    decoded_sha256 = hashlib.sha256(arr_256.tobytes()).hexdigest()
    phash_hex = str(imagehash.phash(resized))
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
    """Inventory Figshare PNGs and Kaggle folders; write manifest and dataset_card.json."""
    cfg = load_config(config_path)
    root = get_project_root()
    hash_resize = int(cfg["audit"]["hash_resize"])
    qcfg = cfg["audit"]["quality"]
    pct = float(cfg["preprocessing"]["figshare_percentile"])

    fig_classes = list(cfg["datasets"]["figshare"]["classes"])
    fig_label_to_id = {c: i for i, c in enumerate(fig_classes)}

    kag_classes = list(cfg["datasets"]["kaggle"]["classes"])
    kag_label_to_id = {c: i for i, c in enumerate(kag_classes)}

    manifest_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []

    # 1. Inventory Figshare from figshare_raw_index.csv
    fig_idx_path = resolve_path(cfg["audit"]["outputs"]["figshare_raw_index"], root)
    if not fig_idx_path.exists():
        raise FileNotFoundError(f"Missing {fig_idx_path}. Run convert_figshare.py first.")
    fig_idx = pd.read_csv(fig_idx_path, dtype={"patient_id": str})

    for row in tqdm(fig_idx.to_dict(orient="records"), total=len(fig_idx), desc="Inventory Figshare"):
        if bool(row["is_corrupt"]):
            manifest_rows.append(
                {
                    "image_id": row["image_id"],
                    "dataset": "figshare",
                    "path": str(row["mat_path"]),
                    "label": str(row["label"]),
                    "label_id": -1,
                    "orig_split": "all",
                    "patient_id": "",
                    "group_id": "",
                    "width": 0,
                    "height": 0,
                    "sha256": "",
                    "phash": "",
                    "dhash": "",
                    "is_corrupt": True,
                    "mask_path": "",
                }
            )
            detail_rows.append(
                {
                    "image_id": row["image_id"],
                    "dataset": "figshare",
                    "decoded_sha256": "",
                    "mode": "",
                    "file_size": 0,
                    "quality_flags": "unreadable",
                }
            )
            continue

        img_path = resolve_path(str(row["image_png_path"]), root)
        mask_rel = str(row["mask_png_path"])
        file_sha = sha256_file(img_path)
        file_size = img_path.stat().st_size

        try:
            with Image.open(img_path) as im:
                orig_mode = im.mode
                arr_u16 = np.asarray(im)
            height, width = arr_u16.shape[:2]
            arr_u8 = figshare_uint16_to_uint8(arr_u16, percentile=pct)
            pil_u8 = Image.fromarray(arr_u8, mode="L")
            metrics = compute_image_hashes_and_stats(pil_u8, hash_resize=hash_resize)
            flags = evaluate_quality_flags(width, height, metrics["pixel_mean"], metrics["pixel_std"], qcfg)
            is_corrupt = False
        except Exception:  # noqa: BLE001
            orig_mode = ""
            width, height = 0, 0
            metrics = {
                "decoded_sha256": "",
                "phash": "",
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

        label = str(row["label"])
        pid = str(row["patient_id"])
        manifest_rows.append(
            {
                "image_id": row["image_id"],
                "dataset": "figshare",
                "path": str(row["image_png_path"]),
                "label": label,
                "label_id": fig_label_to_id[label],
                "orig_split": "all",
                "patient_id": pid,
                "group_id": f"figshare_pid_{pid}",
                "width": int(width),
                "height": int(height),
                "sha256": file_sha,
                "phash": metrics["phash"],
                "dhash": metrics["dhash"],
                "is_corrupt": is_corrupt,
                "mask_path": mask_rel,
            }
        )
        detail_rows.append(
            {
                "image_id": row["image_id"],
                "dataset": "figshare",
                "decoded_sha256": metrics["decoded_sha256"],
                "mode": orig_mode,
                "file_size": int(file_size),
                "quality_flags": ";".join(flags) if flags else "ok",
            }
        )
        stat_rows.append(
            {
                "image_id": row["image_id"],
                "dataset": "figshare",
                "label": label,
                "orig_split": "all",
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

    # 2. Inventory Kaggle folders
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

    # Build dataset_card.json comparing verified counts vs Project Guide Section 3
    fig_df = cast(pd.DataFrame, manifest_df.loc[manifest_df["dataset"] == "figshare"])
    kag_df = cast(pd.DataFrame, manifest_df.loc[manifest_df["dataset"] == "kaggle"])
    fig_det = cast(pd.DataFrame, details_df.loc[details_df["dataset"] == "figshare"])
    kag_det = cast(pd.DataFrame, details_df.loc[details_df["dataset"] == "kaggle"])

    fig_zips = sorted(resolve_path(cfg["paths"]["raw_figshare_zips"], root).glob("*.zip"))
    fig_archive_hashes = {zp.name: sha256_file(zp) for zp in fig_zips}
    cvind_path = resolve_path(cfg["paths"]["raw_figshare_zips"], root) / "cvind.mat"
    if cvind_path.exists():
        fig_archive_hashes["cvind.mat"] = sha256_file(cvind_path)

    kag_train_counts = cast(pd.Series, kag_df.loc[kag_df["orig_split"] == "Training", "label"]).value_counts().to_dict()
    kag_test_counts = cast(pd.Series, kag_df.loc[kag_df["orig_split"] == "Testing", "label"]).value_counts().to_dict()
    fig_counts = cast(pd.Series, fig_df["label"]).value_counts().to_dict()

    dataset_card = {
        "disclaimer": cfg["project"]["disclaimer"],
        "environment": get_env_metadata(),
        "figshare": {
            "source_folder": cfg["paths"]["raw_figshare_zips"],
            "licence": cfg["datasets"]["figshare"]["licence"],
            "total_images": int(len(fig_df)),
            "expected_total_section3": int(cfg["datasets"]["figshare"]["expected_total"]),
            "matches_expected_total": int(len(fig_df)) == int(cfg["datasets"]["figshare"]["expected_total"]),
            "unique_patients": int(cast(pd.Series, fig_df.loc[fig_df["patient_id"] != "", "patient_id"]).nunique()),
            "expected_patients_section3": int(cfg["datasets"]["figshare"]["expected_patients"]),
            "class_counts": {str(k): int(v) for k, v in fig_counts.items()},
            "expected_class_counts_section3": cfg["datasets"]["figshare"]["expected_counts"],
            "label_to_id": fig_label_to_id,
            "corrupt_count": int(cast(pd.Series, fig_df["is_corrupt"]).sum()),
            "quality_flag_counts": {str(k): int(v) for k, v in cast(pd.Series, fig_det["quality_flags"]).value_counts().to_dict().items()},
            "image_modes": {str(k): int(v) for k, v in cast(pd.Series, fig_det["mode"]).value_counts().to_dict().items()},
            "archive_sha256": fig_archive_hashes,
        },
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
    print("Figshare counts:", dataset_card["figshare"]["class_counts"], "| patients:", dataset_card["figshare"]["unique_patients"])
    print("Kaggle Training counts:", dataset_card["kaggle"]["training_class_counts"])
    print("Kaggle Testing counts:", dataset_card["kaggle"]["testing_class_counts"])
    print("Quality flags (Figshare):", dataset_card["figshare"]["quality_flag_counts"])
    print("Quality flags (Kaggle):", dataset_card["kaggle"]["quality_flag_counts"])
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory Figshare and Kaggle datasets into manifest.")
    parser.add_argument("--config", default="configs/audit.yaml", help="Path to audit config YAML.")
    args = parser.parse_args()
    run_inventory(args.config)


if __name__ == "__main__":
    main()
