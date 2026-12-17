"""Unit tests verifying 100% orientation-invariant leak-free Kaggle splits and hashes."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from src.data.deduplication import find_bipartite_near_dup_pairs, find_near_dup_pairs
from src.data.splitting import assert_no_group_overlap
from src.utils.config import get_project_root
from src.utils.io import read_json, sha256_file


def _clean_artifacts():
    root = get_project_root()
    manifest_path = root / "data/manifests/dataset_manifest.csv"
    details_path = root / "data/manifests/inventory_details.csv"
    hashes_path = root / "data/manifests/splits_kaggle_clean_hashes.json"
    removed_path = root / "data/manifests/kaggle_cross_class_removed.csv"
    if not (manifest_path.exists() and details_path.exists() and hashes_path.exists() and removed_path.exists()):
        pytest.skip("Clean Kaggle split manifests not generated yet.")
    manifest = pd.read_csv(manifest_path, dtype={"patient_id": str})
    details = pd.read_csv(details_path)
    hashes = read_json(hashes_path)
    removed = pd.read_csv(removed_path)
    return root, manifest, details, hashes, removed


def test_kaggle_clean_split_hashes_match() -> None:
    root, _, _, hashes, _ = _clean_artifacts()
    assert set(hashes.keys()) == {
        "splits_kaggle_unique_clean.csv",
        "splits_kaggle_grouped_clean.csv",
    }
    for fname, expected_sha in hashes.items():
        fp = root / "data/manifests" / fname
        assert fp.exists(), f"Missing clean Kaggle split file: {fp}"
        assert sha256_file(fp) == expected_sha


@pytest.mark.parametrize(
    "fname",
    ["splits_kaggle_unique_clean.csv", "splits_kaggle_grouped_clean.csv"],
)
def test_kaggle_clean_splits_have_zero_overlap_and_no_removed_ids(fname: str) -> None:
    root, manifest, _, _, removed = _clean_artifacts()
    sp = pd.read_csv(root / "data/manifests" / fname)
    assert len(removed) > 0

    removed_ids = set(removed["image_id"].astype(str).tolist())
    assert set(sp["image_id"].astype(str).tolist()).isdisjoint(removed_ids)

    kag = cast(pd.DataFrame, manifest.loc[manifest["dataset"] == "kaggle", ["image_id", "label", "group_id"]])
    merged = sp.merge(kag, on="image_id", how="left")
    assert bool(merged["label"].notna().all())
    assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    for split_name in ("train", "val", "test"):
        part = cast(pd.DataFrame, merged.loc[merged["split"] == split_name])
        assert len(part) > 0
        assert int(cast(pd.Series, part["label"]).nunique()) == 4


def test_unique_clean_split_has_zero_orientation_leakage() -> None:
    """Verify 0 upright, H-Flip, V-Flip, or Rot180 near-duplicate pairs (pHash <= 4) anywhere in splits_kaggle_unique_clean.csv."""
    root, manifest, details, _, _ = _clean_artifacts()
    sp = pd.read_csv(root / "data/manifests/splits_kaggle_unique_clean.csv")
    df = sp.merge(manifest[["image_id", "phash", "group_id"]], on="image_id", how="left").merge(
        details[["image_id", "decoded_sha256", "phash_hflip", "phash_vflip", "phash_rot180"]],
        on="image_id",
        how="left",
    )

    assert df["group_id"].is_unique, "splits_kaggle_unique_clean.csv must contain at most 1 image per cluster"
    assert df["decoded_sha256"].is_unique, "Duplicate decoded images found in unique clean split"

    up_hashes = df["phash"].tolist()
    assert len(find_near_dup_pairs(up_hashes, threshold=4)) == 0, "Residual upright pHash<=4 pair found!"
    for col in ("phash_hflip", "phash_vflip", "phash_rot180"):
        pairs = find_bipartite_near_dup_pairs(df[col].tolist(), up_hashes, threshold=4)
        assert len(pairs) == 0, f"Residual {col} pHash<=4 leakage pair found ({len(pairs)} pairs)!"
