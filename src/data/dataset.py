"""PyTorch Dataset backed by frozen split CSVs and cached/raw grayscale MRI slices."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import load_grayscale_01, resize_224
from src.utils.config import get_project_root, resolve_path


class BrainMRIDataset(Dataset):
    """Dataset returning (image_tensor, label_id, image_id) for one frozen split & fold."""

    def __init__(
        self,
        manifest_path: str | Path,
        split_path: str | Path,
        split: str,
        fold: int = 0,
        dataset_filter: str | None = None,
        cache_dir: str | Path | None = "data/processed/cache_224",
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        percentile: float = 99.5,
        image_size: int = 224,
        max_samples: int | None = None,
        subset_seed: int = 42,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

        self.root = get_project_root()
        self.split = split
        self.fold = int(fold)
        self.transform = transform
        self.percentile = float(percentile)
        self.image_size = int(image_size)
        self.cache_dir = resolve_path(cache_dir, self.root) if cache_dir is not None else None

        manifest_df = pd.read_csv(resolve_path(manifest_path, self.root), dtype={"patient_id": str})
        manifest_df = cast(pd.DataFrame, manifest_df.loc[~manifest_df["is_corrupt"]].copy())
        if dataset_filter is not None:
            manifest_df = cast(pd.DataFrame, manifest_df.loc[manifest_df["dataset"] == dataset_filter].copy())

        split_df = pd.read_csv(resolve_path(split_path, self.root))
        split_df = cast(
            pd.DataFrame,
            split_df.loc[(split_df["fold"] == self.fold) & (split_df["split"] == self.split)].copy(),
        )

        merged = split_df.merge(
            cast(pd.DataFrame, manifest_df[["image_id", "dataset", "path", "label", "label_id", "group_id"]]),
            on="image_id",
            how="inner",
        )
        if merged.empty:
            raise ValueError(f"Empty dataset for split={split}, fold={fold}, dataset={dataset_filter}")

        if max_samples is not None and max_samples < len(merged):
            merged = merged.sample(n=int(max_samples), random_state=subset_seed).reset_index(drop=True)

        self.df = merged.reset_index(drop=True)
        self.image_ids = self.df["image_id"].tolist()
        self.datasets = self.df["dataset"].tolist()
        self.paths = self.df["path"].tolist()
        self.label_ids = self.df["label_id"].astype(int).tolist()
        self.labels = self.df["label"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def _load_224_array(self, idx: int) -> np.ndarray:
        img_id = self.image_ids[idx]
        ds_name = self.datasets[idx]
        if self.cache_dir is not None:
            npy_path = self.cache_dir / ds_name / f"{img_id}.npy"
            if npy_path.exists():
                return np.load(npy_path).astype(np.float32)

        raw_abs = resolve_path(self.paths[idx], self.root)
        img_01 = load_grayscale_01(raw_abs, ds_name, percentile=self.percentile)
        return resize_224(img_01, image_size=self.image_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        arr = self._load_224_array(idx)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(torch.float32)  # (1, H, W)
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, self.label_ids[idx], self.image_ids[idx]
