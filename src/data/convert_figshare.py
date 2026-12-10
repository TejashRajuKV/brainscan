"""Convert Figshare .mat slices into 16-bit PNG images, 8-bit PNG masks, and an index CSV."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pandas as pd
import scipy.io
from PIL import Image
from tqdm import tqdm

from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir


def _natural_mat_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def extract_figshare_zips(zips_dir: Path, out_dir: Path) -> list[Path]:
    """Extract Figshare zip archives if .mat files are not already present."""
    ensure_dir(out_dir)
    existing = sorted(out_dir.rglob("*.mat"), key=_natural_mat_key)
    if len(existing) >= 3064:
        return existing

    zips = sorted(zips_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No .zip files found in {zips_dir} and no .mat files in {out_dir}")
    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(out_dir)
    return sorted(out_dir.rglob("*.mat"), key=_natural_mat_key)


def _decode_h5_pid(pid_ds: Any) -> str:
    arr = np.asarray(pid_ds[:]).flatten()
    chars: list[str] = []
    for val in arr:
        code = int(val)
        if code > 0:
            chars.append(chr(code))
    return "".join(chars).strip()


def load_figshare_mat(mat_path: Path) -> dict[str, Any]:
    """Load a Figshare .mat file using HDF5 (v7.3) with scipy.io.loadmat fallback."""
    try:
        with h5py.File(mat_path, "r") as f:
            g = f["cjdata"]
            assert isinstance(g, h5py.Group)
            # MATLAB HDF5 stores arrays in column-major order; transpose 2D arrays to (H, W).
            image = np.asarray(cast(h5py.Dataset, g["image"])[:]).T
            mask = np.asarray(cast(h5py.Dataset, g["tumorMask"])[:]).T
            label_int = int(np.asarray(cast(h5py.Dataset, g["label"])[:]).flat[0])
            pid = _decode_h5_pid(g["PID"])
            loader = "h5py"
    except OSError:
        mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        cj = mat["cjdata"]
        image = np.asarray(cj.image)
        mask = np.asarray(cj.tumorMask)
        label_int = int(np.asarray(cj.label).flat[0])
        pid_raw = cj.PID
        pid = str(pid_raw).strip()
        loader = "scipy"

    return {
        "image": image,
        "mask": mask,
        "raw_label": label_int,
        "patient_id": pid,
        "loader": loader,
    }


def convert_figshare_dataset(config_path: str | Path = "configs/audit.yaml") -> pd.DataFrame:
    """Convert all Figshare .mat files to PNG images + binary mask PNGs."""
    cfg = load_config(config_path)
    root = get_project_root()
    zips_dir = resolve_path(cfg["paths"]["raw_figshare_zips"], root)
    mat_dir = resolve_path(cfg["paths"]["raw_figshare_mat"], root)
    img_out_dir = ensure_dir(resolve_path(cfg["paths"]["processed_figshare_images"], root))
    mask_out_dir = ensure_dir(resolve_path(cfg["paths"]["processed_figshare_masks"], root))
    index_out = resolve_path(cfg["audit"]["outputs"]["figshare_raw_index"], root)
    ensure_dir(index_out.parent)

    raw_label_map = {int(k): str(v) for k, v in cfg["datasets"]["figshare"]["raw_label_map"].items()}
    pct = float(cfg["preprocessing"]["figshare_percentile"])

    mat_files = extract_figshare_zips(zips_dir, mat_dir)
    rows: list[dict[str, Any]] = []
    negative_count = 0
    corrupt_count = 0

    for mat_path in tqdm(mat_files, desc="Converting Figshare .mat"):
        stem = mat_path.stem
        image_id = f"figshare_{stem.zfill(4)}"
        img_png_rel = f"{cfg['paths']['processed_figshare_images']}/{stem}.png"
        mask_png_rel = f"{cfg['paths']['processed_figshare_masks']}/{stem}_mask.png"
        img_png_abs = img_out_dir / f"{stem}.png"
        mask_png_abs = mask_out_dir / f"{stem}_mask.png"

        try:
            data = load_figshare_mat(mat_path)
            img = data["image"]
            mask = data["mask"]
            raw_label = data["raw_label"]
            pid = data["patient_id"]

            if img.ndim != 2 or mask.ndim != 2 or img.shape != mask.shape:
                raise ValueError(f"Unexpected shapes: image={img.shape}, mask={mask.shape}")
            if raw_label not in raw_label_map:
                raise ValueError(f"Unknown raw_label={raw_label}")
            if not pid:
                raise ValueError("Empty patient_id")

            raw_min = float(img.min())
            raw_max = float(img.max())
            had_neg = raw_min < 0
            if had_neg:
                negative_count += 1

            img_nonneg = np.clip(img.astype(np.float64), 0.0, 65535.0)
            p995 = float(np.percentile(img_nonneg, pct))

            # Save full-precision 16-bit PNG for downstream percentile scaling
            img_u16 = np.round(img_nonneg).astype(np.uint16)
            Image.fromarray(img_u16).save(img_png_abs)

            # Save binary mask as 0 / 255 uint8 PNG
            mask_u8 = (mask > 0).astype(np.uint8) * 255
            Image.fromarray(mask_u8).save(mask_png_abs)

            h, w = img.shape
            rows.append(
                {
                    "image_id": image_id,
                    "stem": stem,
                    "mat_path": str(mat_path.relative_to(root)),
                    "image_png_path": img_png_rel,
                    "mask_png_path": mask_png_rel,
                    "raw_label": raw_label,
                    "label": raw_label_map[raw_label],
                    "patient_id": pid,
                    "width": int(w),
                    "height": int(h),
                    "raw_dtype": str(img.dtype),
                    "raw_min": raw_min,
                    "raw_max": raw_max,
                    "raw_p995": p995,
                    "had_negative": bool(had_neg),
                    "loader": data["loader"],
                    "is_corrupt": False,
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            corrupt_count += 1
            rows.append(
                {
                    "image_id": image_id,
                    "stem": stem,
                    "mat_path": str(mat_path),
                    "image_png_path": "",
                    "mask_png_path": "",
                    "raw_label": -1,
                    "label": "",
                    "patient_id": "",
                    "width": 0,
                    "height": 0,
                    "raw_dtype": "",
                    "raw_min": np.nan,
                    "raw_max": np.nan,
                    "raw_p995": np.nan,
                    "had_negative": False,
                    "loader": "",
                    "is_corrupt": True,
                    "error": str(exc),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(index_out, index=False)
    print(f"Converted {len(df)} Figshare .mat files -> {index_out}")
    print(f"  Corrupt: {corrupt_count}, Had negative values (clipped to 0): {negative_count}")
    if not df.empty:
        valid = cast(pd.DataFrame, df.loc[~df["is_corrupt"]])
        print(f"  Valid slices: {len(valid)}, Unique patients: {valid['patient_id'].nunique()}")
        print("  Class counts:", valid["label"].value_counts().to_dict())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Figshare .mat dataset to PNG images and masks.")
    parser.add_argument("--config", default="configs/audit.yaml", help="Path to audit config YAML.")
    args = parser.parse_args()
    convert_figshare_dataset(args.config)


if __name__ == "__main__":
    main()
