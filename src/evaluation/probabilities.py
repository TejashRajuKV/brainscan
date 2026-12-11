"""Validate and combine classifier outputs in the declared class order."""

import numpy as np


def mean_probabilities(members) -> np.ndarray:
    values = np.asarray(members, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(axis=-1), 1):
        raise ValueError("Expected finite probability distributions.")
    return values.mean(axis=0)
