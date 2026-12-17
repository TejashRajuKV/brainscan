"""Unit tests verifying frozen Kaggle split integrity and zero group leakage."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from src.data.splitting import assert_no_group_overlap
from src.utils.config import get_project_root
from src.utils.io import read_json, sha256_file


def _manifest_and_hashes():
    root = get_project_root()
    manifest_path = root / "data/manifests/dataset_manifest.csv"
    hashes_path = root / "data/manifests/splits_hashes.json"
    if not manifest_path.exists() or not hashes_path.exists():
        pytest.skip("Manifests or frozen split hashes not generated yet.")
    manifest = pd.read_csv(manifest_path, dtype={"patient_id": str})
    hashes = read_json(hashes_path)
    return root, manifest, hashes


def test_frozen_split_hashes_match() -> None:
    root, _, hashes = _manifest_and_hashes()
    for fname, expected_sha in hashes.items():
        fp = root / "data/manifests" / fname
        assert fp.exists(), f"Missing frozen split file: {fp}"
        actual = sha256_file(fp)
        assert actual == expected_sha, f"Hash mismatch for {fname}: expected {expected_sha}, got {actual}"


@pytest.mark.parametrize(
    "fname,require_all_test_classes",
    [
        ("splits_kaggle_grouped.csv", True),
        ("splits_kaggle_official.csv", False),
    ],
)
def test_zero_group_overlap(fname: str, require_all_test_classes: bool) -> None:
    root, manifest, _ = _manifest_and_hashes()
    sp = pd.read_csv(root / "data/manifests" / fname)
    sub = cast(pd.DataFrame, manifest.loc[manifest["dataset"] == "kaggle", ["image_id", "label", "group_id", "orig_split"]])
    merged = sp.merge(sub, on="image_id", how="left")

    assert bool(merged["label"].notna().all()), f"Unmatched image_id in {fname}"
    assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    n_classes = int(cast(pd.Series, sub["label"]).nunique())
    for fold_id, fold_df in merged.groupby("fold"):
        assert cast(pd.Series, fold_df["image_id"]).is_unique, f"Duplicate image_id in {fname} fold {fold_id}"
        for split_name in ("train", "val", "test"):
            part = cast(pd.DataFrame, fold_df.loc[fold_df["split"] == split_name])
            assert len(part) > 0, f"Empty {split_name} split in {fname} fold {fold_id}"
            if split_name in ("train", "val") or require_all_test_classes:
                assert int(cast(pd.Series, part["label"]).nunique()) == n_classes, (
                    f"Missing class in {fname} fold {fold_id} {split_name}: "
                    f"{cast(pd.Series, part['label']).value_counts().to_dict()}"
                )


def test_kaggle_official_clean_test_has_no_train_twin() -> None:
    root, manifest, _ = _manifest_and_hashes()
    sp = pd.read_csv(root / "data/manifests/splits_kaggle_official.csv")
    kag = cast(pd.DataFrame, manifest.loc[manifest["dataset"] == "kaggle", ["image_id", "group_id", "orig_split"]])
    merged = sp.merge(kag, on="image_id", how="left")

    train_val_groups = set(merged[merged["split"].isin(["train", "val"])]["group_id"])
    test_groups = set(merged[merged["split"] == "test"]["group_id"])
    assert train_val_groups.isdisjoint(test_groups), "Official clean test shares group_id with train/val!"
    assert (merged[merged["split"] == "test"]["orig_split"] == "Testing").all()
    assert (merged[merged["split"].isin(["train", "val"])]["orig_split"] == "Training").all()
