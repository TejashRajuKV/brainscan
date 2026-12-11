"""Shared frozen split and checkpoint handling for the transfer-learning study."""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import torch
from torch import nn

from src.data.dataset import BrainMRIDataset
from src.data.preprocessing import build_transforms
from src.data.splitting import REVIEWED_FIGSHARE_CV
from src.models.classifiers import build_classifier
from src.utils.config import get_project_root, resolve_path
from src.utils.io import read_json, sha256_file

MANIFESTS = get_project_root() / "data/manifests"
STUDY_SPLITS = {
    "figshare": REVIEWED_FIGSHARE_CV,
    "kaggle": "splits_kaggle_grouped.csv",
}
SEEDS = (42, 123, 2026)


def frozen_split(filename: str) -> tuple[Path, str]:
    expected = read_json(MANIFESTS / "splits_hashes.json").get(filename)
    if not expected:
        raise ValueError(f"{filename!r} is not a registered frozen split")
    path = MANIFESTS / filename
    if sha256_file(path) != expected:
        raise ValueError(f"Frozen split checksum mismatch: {path}")
    return path, expected


class StudyCheckpoint(NamedTuple):
    model: nn.Module
    metadata: dict
    test: BrainMRIDataset

    normalize: Callable[[torch.Tensor], torch.Tensor]


def load_study_checkpoint(
    checkpoint: str | Path, device: torch.device, *, cache_dir: str | Path | None = None,
) -> StudyCheckpoint:
    state = torch.load(resolve_path(checkpoint), map_location="cpu", weights_only=True)
    config = state["config"]
    path, digest = frozen_split(state["split_file"])
    if digest != state["split_sha256"]:
        raise ValueError("The checkpoint was trained on a different split")
    model = build_classifier(config["model"], len(state["class_names"]), pretrained=False)
    model.load_state_dict(state["state_dict"])
    test = BrainMRIDataset(
        MANIFESTS / "dataset_manifest.csv", path, "test", fold=state["fold"],
        dataset_filter=state["dataset"], cache_dir=cache_dir if cache_dir is not None else config["paths"]["cache_224"],
        image_size=config["preprocessing"]["image_size"],
        percentile=config["preprocessing"]["figshare_percentile"],
    )
    normalize = build_transforms(
        "test", config["model"]["in_channels"], state["norm_mean"], state["norm_std"],
    )
    return StudyCheckpoint(model.to(device).eval(), state, test, normalize)


def study_manifest(dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(MANIFESTS / "dataset_manifest.csv", dtype={"patient_id": str})
    return frame.loc[(frame["dataset"] == dataset) & ~frame["is_corrupt"]].set_index("image_id")
