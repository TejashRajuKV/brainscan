import numpy as np
import pytest
from scipy.special import softmax

from experiments.run_calibration import fit_temperature, validation_threshold


def test_temperature_rescales_confidence_and_preserves_labels():
    logits = np.array([[8, 0], [8, 0], [0, 8], [0, 8]], dtype=float)
    labels = np.array([0, 1, 0, 1])
    temperature = fit_temperature(logits, labels)
    before = softmax(logits, axis=1)
    after = softmax(logits / temperature, axis=1)
    assert temperature > 1
    assert np.array_equal(before.argmax(axis=1), after.argmax(axis=1))
    assert after.max(axis=1).mean() < before.max(axis=1).mean()


def test_validation_threshold_keeps_requested_fraction_with_ties():
    confidence = np.array([0.6, 0.7, 0.7, 0.9])
    threshold = validation_threshold(confidence, 0.5)
    assert threshold == pytest.approx(0.7)
    assert (confidence >= threshold).mean() >= 0.5
