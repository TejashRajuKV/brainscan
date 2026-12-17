"""Remove verified orientation-invariant cross-class duplicates and freeze 100% leak-free Kaggle splits."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from PIL import Image

from src.data.preprocessing import get_or_compute_norm_stats
from src.data.splitting import assert_no_group_overlap, make_single_holdout_split
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, sha256_file, write_json


def _load_normalized_gray(path: Path, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Load an image as a min-max normalized float32 grayscale array resized to `size`."""
    with Image.open(path) as im:
        arr = np.asarray(im, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, :3].mean(axis=2)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx > mn:
        arr = (arr - mn) / (mx - mn)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    im_u8 = Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    resized = im_u8.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _max_cross_class_pearson(group_rows: pd.DataFrame, root: Path) -> float:
    """Compute max pairwise Pearson correlation across {orig, hflip, vflip, rot180} for different labels."""
    arrays: list[np.ndarray] = []
    labels: list[str] = []
    for row in group_rows.to_dict(orient="records"):
        img_path = resolve_path(str(row["path"]), root)
        arrays.append(_load_normalized_gray(img_path))
        labels.append(str(row["label"]))

    max_r = -1.0
    n = len(arrays)
    for i in range(n):
        a = arrays[i].ravel()
        sa = float(a.std())
        if sa <= 1e-8:
            continue
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                continue
            arr_j = arrays[j]
            variants = (
                arr_j,
                arr_j[:, ::-1],
                arr_j[::-1, :],
                arr_j[::-1, ::-1],
            )
            for v in variants:
                b = v.ravel()
                sb = float(b.std())
                if sb <= 1e-8:
                    continue
                r = float(np.corrcoef(a, b)[0, 1])
                if np.isfinite(r) and r > max_r:
                    max_r = r
    return max_r


def find_verified_cross_class_duplicates(
    manifest_df: pd.DataFrame,
    dup_groups_df: pd.DataFrame,
    root: Path,
    pearson_threshold: float = 0.90,
) -> pd.DataFrame:
    """Identify Kaggle images in orientation-invariant near-duplicate groups spanning >1 class."""
    kag_conflicts = cast(
        pd.DataFrame,
        dup_groups_df.loc[
            (dup_groups_df["dataset"] == "kaggle")
            & (dup_groups_df["has_label_conflict"].astype(bool))
        ].copy(),
    )
    kag_manifest = cast(
        pd.DataFrame,
        manifest_df.loc[(manifest_df["dataset"] == "kaggle") & (~manifest_df["is_corrupt"])].copy(),
    )

    removed_frames: list[pd.DataFrame] = []
    for gid in sorted(kag_conflicts["group_id"].astype(str).unique().tolist()):
        grp_rows = cast(pd.DataFrame, kag_manifest.loc[kag_manifest["group_id"] == gid].copy())
        if int(cast(pd.Series, grp_rows["label"]).nunique()) <= 1:
            continue
        max_r = _max_cross_class_pearson(grp_rows, root)
        if max_r >= float(pearson_threshold):
            rec = grp_rows[["image_id", "label", "orig_split", "group_id"]].copy()
            rec["max_cross_class_pearson_r"] = round(max_r, 6)
            rec["reason"] = f"cross_class_orient_duplicate_pearson_r>={pearson_threshold:.2f}"
            removed_frames.append(cast(pd.DataFrame, rec))

    if not removed_frames:
        return pd.DataFrame(
            columns=[
                "image_id",
                "label",
                "orig_split",
                "group_id",
                "max_cross_class_pearson_r",
                "reason",
            ]
        )
    removed_df = pd.concat(removed_frames, ignore_index=True)
    return removed_df.sort_values(["group_id", "image_id"]).reset_index(drop=True)


def generate_kaggle_clean_splits(
    config_path: str | Path = "configs/audit.yaml",
    pearson_threshold: float = 0.90,
    force_regenerate: bool = False,
) -> dict[str, Any]:
    """Remove verified cross-class duplicates and freeze 100% leak-free Kaggle splits."""
    cfg = load_config(config_path)
    root = get_project_root()
    seed = int(cfg["primary_seed"])

    manifests_dir = ensure_dir(resolve_path(cfg["paths"]["manifests_dir"], root))
    unique_out = manifests_dir / "splits_kaggle_unique_clean.csv"
    grouped_out = manifests_dir / "splits_kaggle_grouped_clean.csv"
    hashes_out = manifests_dir / "splits_kaggle_clean_hashes.json"
    removed_out = manifests_dir / "kaggle_cross_class_removed.csv"

    existing = [p.name for p in (unique_out, grouped_out) if p.exists()]
    if existing and not force_regenerate:
        raise FileExistsError(
            f"Clean Kaggle split files already exist ({existing}). "
            "Pass --force-regenerate to rebuild."
        )

    manifest_df = pd.read_csv(
        resolve_path(cfg["audit"]["outputs"]["dataset_manifest"], root),
        dtype={"patient_id": str},
    )
    dup_groups_df = pd.read_csv(manifests_dir / "duplicate_groups.csv")

    removed_df = find_verified_cross_class_duplicates(
        manifest_df=manifest_df,
        dup_groups_df=dup_groups_df,
        root=root,
        pearson_threshold=pearson_threshold,
    )
    removed_ids = set(removed_df["image_id"].astype(str).tolist())

    kag_clean_df = cast(
        pd.DataFrame,
        manifest_df.loc[
            (manifest_df["dataset"] == "kaggle")
            & (~manifest_df["is_corrupt"])
            & (~cast(pd.Series, manifest_df["image_id"]).isin(list(removed_ids)))
        ].copy(),
    ).reset_index(drop=True)

    # 1. Primary 100%-leak-free split: 1 canonical highest-resolution image per orientation-invariant cluster
    kag_clean_df["area"] = kag_clean_df["width"].astype(int) * kag_clean_df["height"].astype(int)
    kag_unique_df = (
        kag_clean_df.sort_values(["group_id", "area", "image_id"], ascending=[True, False, True])
        .drop_duplicates("group_id")
        .reset_index(drop=True)
    )
    kag_unique_clean = make_single_holdout_split(
        kag_unique_df,
        n_splits=7,
        seed=seed,
        group_col=None,
        fold_id=0,
    )

    # 2. Full grouped split (keeps all same-cluster copies together inside one partition)
    kag_grouped_clean = make_single_holdout_split(
        kag_clean_df,
        n_splits=7,
        seed=seed,
        group_col="group_id",
        fold_id=0,
    )

    for sp_df, base_df in ((kag_unique_clean, kag_unique_df), (kag_grouped_clean, kag_clean_df)):
        merged = sp_df.merge(
            cast(pd.DataFrame, base_df[["image_id", "group_id"]]),
            on="image_id",
            how="left",
        )
        assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    removed_df.to_csv(removed_out, index=False)
    kag_unique_clean.to_csv(unique_out, index=False)
    kag_grouped_clean.to_csv(grouped_out, index=False)

    hashes = {
        unique_out.name: sha256_file(unique_out),
        grouped_out.name: sha256_file(grouped_out),
    }
    write_json(hashes, hashes_out)

    cnn_cfg_path = root / "configs/cnn.yaml"
    cfg_for_stats = str(cnn_cfg_path if cnn_cfg_path.exists() else config_path)
    stats = {
        unique_out.name: get_or_compute_norm_stats(unique_out, fold=0, config_path=cfg_for_stats),
        grouped_out.name: get_or_compute_norm_stats(grouped_out, fold=0, config_path=cfg_for_stats),
    }

    print(
        f"Removed {len(removed_df)} verified cross-class duplicate images "
        f"({removed_df['group_id'].nunique()} groups) -> {removed_out}"
    )
    print(f"Wrote {unique_out} ({len(kag_unique_clean)} rows)")
    print(f"Wrote {grouped_out} ({len(kag_grouped_clean)} rows)")
    print(f"Froze hashes -> {hashes_out}")
    return {
        "removed_count": int(len(removed_df)),
        "unique_clean_count": int(len(kag_unique_clean)),
        "grouped_clean_count": int(len(kag_grouped_clean)),
        "hashes": hashes,
        "norm_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove verified cross-class duplicates from Kaggle and freeze leak-free splits."
    )
    parser.add_argument("--config", default="configs/audit.yaml", help="Audit config YAML path.")
    parser.add_argument(
        "--pearson-threshold",
        type=float,
        default=0.90,
        help="Minimum orientation-invariant cross-class Pearson correlation for duplicate conflict removal.",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Allow overwriting existing clean Kaggle split CSVs.",
    )
    args = parser.parse_args()
    generate_kaggle_clean_splits(
        config_path=args.config,
        pearson_threshold=args.pearson_threshold,
        force_regenerate=args.force_regenerate,
    )


if __name__ == "__main__":
    main()
