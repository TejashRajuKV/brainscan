"""Unit tests verifying frozen split integrity and zero patient/group leakage."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from src.data.splitting import (
    REVIEWED_FIGSHARE_CV,
    REVIEWED_FIGSHARE_DEMO,
    assert_no_group_overlap,
    figshare_review_groups,
)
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
    "fname,dataset,group_cols",
    [
        ("splits_figshare_patient.csv", "figshare", ["patient_id", "group_id"]),
        ("splits_figshare_patient_demo.csv", "figshare", ["patient_id", "group_id"]),
        (REVIEWED_FIGSHARE_CV, "figshare", ["patient_id", "group_id", "review_group"]),
        (REVIEWED_FIGSHARE_DEMO, "figshare", ["patient_id", "group_id", "review_group"]),
        ("splits_kaggle_grouped.csv", "kaggle", ["group_id"]),
        ("splits_kaggle_official.csv", "kaggle", ["group_id"]),
    ],
)
def test_zero_group_and_patient_overlap(fname: str, dataset: str, group_cols: list[str]) -> None:
    root, manifest, _ = _manifest_and_hashes()
    sp = pd.read_csv(root / "data/manifests" / fname)
    sub = cast(pd.DataFrame, manifest.loc[manifest["dataset"] == dataset, ["image_id", "label", "patient_id", "group_id", "orig_split"]])
    merged = sp.merge(sub, on="image_id", how="left")

    assert bool(merged["label"].notna().all()), f"Unmatched image_id in {fname}"
    if "review_group" in group_cols:
        assert len(merged) == merged["fold"].nunique() * len(sub)
        merged["review_group"] = figshare_review_groups(merged["patient_id"])
    for gcol in group_cols:
        assert_no_group_overlap(merged, split_col="split", group_col=gcol)

    # Check each fold has unique image_ids and all classes in train/val/test
    n_classes = int(cast(pd.Series, sub["label"]).nunique())
    for fold_id, fold_df in merged.groupby("fold"):
        assert cast(pd.Series, fold_df["image_id"]).is_unique, f"Duplicate image_id in {fname} fold {fold_id}"
        for split_name in ("train", "val", "test"):
            part = cast(pd.DataFrame, fold_df.loc[fold_df["split"] == split_name])
            assert len(part) > 0, f"Empty {split_name} split in {fname} fold {fold_id}"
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


def test_linked_kaggle_split_matches_audit():
    from src.data.kaggle_linked import NAME, validate_linked_split

    root, _, _ = _manifest_and_hashes()
    folder = root / "data/manifests"
    report = validate_linked_split(folder, folder / NAME)
    assert report == read_json(root / "results/tables/kaggle_linked_audit.json")["linked"]
    assert report["crossing_candidate_patient_ids"] == report["crossing_duplicate_groups"] == 0


def test_links_propagate_through_duplicates_and_ambiguous_matches():
    from src.data.kaggle_linked import linked_groups

    images = pd.DataFrame({
        "image_id": list("abcdef"),
        "group_id": list("aacdef"),
        "sha256": list("abcdef"),
        "phash": list("abcdef"),
        "dhash": list("abcdde"),
    })
    links = pd.DataFrame({
        "kaggle_image_id": list("bccd"),
        "figshare_patient_id": ["MR123A", "MR123B", "456", "456"],
    })
    groups = linked_groups(images, links)
    assert groups.iloc[:5].nunique() == 1
    assert groups.iloc[5] != groups.iloc[0]
    with pytest.raises(ValueError, match="inconsistent"):
        linked_groups(images, links.assign(kaggle_image_id="missing"))
