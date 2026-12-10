"""Unit tests for preprocessing, transforms, and training-only normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.preprocessing import build_transforms, compute_train_mean_std, load_grayscale_01, resize_224


def test_figshare_uint16_percentile_scaling(tmp_path) -> None:
    arr = np.zeros((32, 32), dtype=np.uint16)
    arr[:16, :] = 1000
    arr[0, 0] = 60000  # extreme hot pixel outlier
    p = tmp_path / "fig.png"
    Image.fromarray(arr).save(p)

    out = load_grayscale_01(p, dataset="figshare", percentile=99.5)
    assert out.dtype == np.float32
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert np.isclose(out[0, 0], 1.0)
    # Bulk signal should not be crushed by the single hot pixel
    assert out[1, 1] > 0.5


def test_val_and_test_transforms_are_deterministic_and_unaugmented() -> None:
    x = torch.rand(1, 224, 224, dtype=torch.float32)
    for split in ("val", "test"):
        tf_1ch = build_transforms(split, in_channels=1, mean=0.25, std=0.5)
        y1 = tf_1ch(x.clone())
        y2 = tf_1ch(x.clone())
        assert y1.shape == (1, 224, 224)
        assert torch.allclose(y1, y2)
        assert torch.allclose(y1, (x - 0.25) / 0.5)

        tf_3ch = build_transforms(split, in_channels=3)
        y3 = tf_3ch(x.clone())
        assert y3.shape == (3, 224, 224)
        assert torch.allclose(y3, tf_3ch(x.clone()))


def test_train_transform_preserves_shape() -> None:
    x = torch.rand(1, 224, 224, dtype=torch.float32)
    tf_train = build_transforms("train", in_channels=1, mean=0.2, std=0.3)
    y = tf_train(x)
    assert y.shape == (1, 224, 224)
    assert y.dtype == torch.float32


def test_compute_train_mean_std_ignores_val_and_test(tmp_path) -> None:
    p_tr = tmp_path / "tr.png"
    p_te = tmp_path / "te.png"
    Image.fromarray(np.full((64, 64), 51, dtype=np.uint8)).save(p_tr)   # 51/255 = 0.2
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(p_te)  # 1.0 (must be ignored)

    manifest = pd.DataFrame(
        [
            {"image_id": "id_tr", "dataset": "kaggle", "path": str(p_tr)},
            {"image_id": "id_te", "dataset": "kaggle", "path": str(p_te)},
        ]
    )
    splits = pd.DataFrame(
        [
            {"image_id": "id_tr", "split": "train", "fold": 0},
            {"image_id": "id_te", "split": "test", "fold": 0},
        ]
    )
    mean, std = compute_train_mean_std(manifest, splits, fold=0, cache_dir=None, root=tmp_path, image_size=64)
    assert np.isclose(mean, 0.2, atol=1e-3)
    assert std > 0.0
    assert resize_224(np.zeros((64, 64), dtype=np.float32), image_size=224).shape == (224, 224)
