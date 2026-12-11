"""One-class image screening with a validation-selected acceptance threshold."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


def image_features(image: np.ndarray) -> np.ndarray:
    small = np.asarray(
        Image.fromarray(np.asarray(image, dtype=np.float32)).resize((7, 7), Image.Resampling.BOX)
    )
    return np.r_[
        small.ravel(), np.percentile(image, [5, 25, 50, 75, 95]),
        np.abs(np.diff(image, axis=0)).mean(), np.abs(np.diff(image, axis=1)).mean(),
    ]


@dataclass(frozen=True)
class ImageScreen:
    center: np.ndarray
    precision: np.ndarray
    threshold: float

    @classmethod
    def from_record(cls, record: dict) -> "ImageScreen":
        center = np.asarray(record["center"], dtype=float)
        precision = np.asarray(record["precision"], dtype=float)
        threshold = float(record["threshold"])
        n = len(image_features(np.zeros((16, 16))))
        if (center.shape != (n,) or precision.shape != (n, n)
                or not np.isfinite(center).all() or not np.isfinite(precision).all()
                or not np.isfinite(threshold) or threshold <= 0):
            raise ValueError("Invalid image-screen parameters.")
        return cls(center, precision, threshold)

    def distances(self, features: np.ndarray) -> np.ndarray:
        delta = features - self.center
        return np.einsum("...i,ij,...j->...", delta, self.precision, delta)

    def rejects(self, image: np.ndarray) -> bool:
        return bool(self.distances(image_features(image)) > self.threshold)
