"""Conservative sensitivity analysis. Similarity links are not verified patient IDs."""
from pathlib import Path

import pandas as pd
from scipy.cluster.hierarchy import DisjointSet

from src.data.splitting import figshare_review_groups, make_single_holdout_split
from src.utils.config import get_project_root
from src.utils.io import read_json, sha256_file, write_json

NAME = "splits_kaggle_linked.csv"


def linked_groups(images: pd.DataFrame, links: pd.DataFrame) -> pd.Series:
    ids = images.image_id
    keys = ["group_id", "sha256", "phash", "dhash"]
    if ids.duplicated().any() or images[["image_id", *keys]].isna().any().any():
        raise ValueError("Incomplete image audit or repeated image ID")
    if (links.empty or links.figshare_patient_id.isna().any()
            or not links.kaggle_image_id.isin(ids).all()):
        raise ValueError("Missing or inconsistent Figshare links")
    components = DisjointSet(ids)
    for key in keys:
        for image, first in zip(ids, images.groupby(key).image_id.transform("first")):
            components.merge(image, first)
    cases = figshare_review_groups(links.figshare_patient_id)
    for _, members in links.groupby(cases).kaggle_image_id:
        for image in members:
            components.merge(image, members.iloc[0])
    representatives = {}
    for group in components.subsets():
        representatives.update(dict.fromkeys(group, min(group)))
    return ids.map(representatives)


def audit(images, links, split):
    if (split.image_id.duplicated().any() or set(split.image_id) != set(images.image_id)
            or split.split.isna().any() or set(split.split) != {"train", "val", "test"}
            or not split.fold.eq(0).all()):
        raise ValueError("Expected exactly one partition per image for fold 0")
    assignments = split.set_index("image_id").split
    counts = pd.crosstab(images.label, images.image_id.map(assignments))
    if (counts == 0).any().any():
        raise ValueError("Missing class in a partition")

    def crossings(ids, groups):
        return int((ids.map(assignments).groupby(groups).nunique() > 1).sum())

    return {
        "class_counts": counts.to_dict(),
        "crossing_duplicate_groups": crossings(images.image_id, images.group_id),
        "crossing_candidate_patient_ids": crossings(links.kaggle_image_id, links.figshare_patient_id),
        "crossing_components": crossings(images.image_id, images.component),
    }


def load_inputs(root: Path):
    manifest = pd.read_csv(root / "dataset_manifest.csv", dtype={"patient_id": str})
    images = manifest.loc[(manifest.dataset == "kaggle") & ~manifest.is_corrupt].copy()
    links = pd.read_csv(root / "overlap_kaggle_figshare.csv", dtype=str)
    patients = manifest.loc[manifest.dataset == "figshare"].set_index("image_id").patient_id
    if not links.figshare_image_id.map(patients).eq(links.figshare_patient_id).all():
        raise ValueError("Stale Figshare patient mapping")
    images["component"] = linked_groups(images, links)
    return images, links


def validate_linked_split(root: Path, path: Path):
    expected = read_json(root / "splits_hashes.json").get(NAME)
    if sha256_file(path) != expected:
        raise ValueError("Frozen linked split checksum mismatch")
    images, links = load_inputs(root)
    report = audit(images, links, pd.read_csv(path))
    if report["crossing_components"]:
        raise ValueError("Linked groups span partitions")
    return report


def build(root: Path):
    images, links = load_inputs(root)
    split = make_single_holdout_split(images, group_col="component", seed=42)
    report = {"original": audit(images, links, pd.read_csv(root / "splits_kaggle_grouped.csv")),
              "linked": audit(images, links, split)}
    if report["linked"]["crossing_components"]:
        raise ValueError("Linked groups span partitions")
    path = root / NAME
    registry = root / "splits_hashes.json"
    hashes = read_json(registry)
    if path.exists() or NAME in hashes:
        if sha256_file(path) != hashes.get(NAME) or not split.equals(pd.read_csv(path)):
            raise ValueError("Frozen linked split differs from regeneration")
    else:
        split.to_csv(path, index=False, lineterminator="\n")
        hashes[NAME] = sha256_file(path)
        write_json(hashes, registry)
    return report


if __name__ == "__main__":
    project = get_project_root()
    report = build(project / "data/manifests")
    print(report)
    write_json(report, project / "results/tables/kaggle_linked_audit.json")
