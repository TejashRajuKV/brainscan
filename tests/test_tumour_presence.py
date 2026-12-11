import numpy as np

from experiments.shortcut_learning.run_e06_image_check import presence_metrics


def test_tumour_presence_keeps_abstentions_out_of_the_confusion_counts():
    labels = np.array([True, True, True, False, False, False])
    predicted = np.array([True, False, False, False, True, True])
    accepted = np.array([True, True, False, True, True, False])

    assert presence_metrics(labels, predicted, accepted) == {
        "true_negatives": 1, "false_positives": 1,
        "false_negatives": 1, "true_positives": 1,
        "abstained_tumour": 1, "abstained_no_tumour": 1,
        "coverage": 4 / 6, "sensitivity_accepted": 0.5, "specificity_accepted": 0.5,
    }

    rejected = presence_metrics(labels, predicted, np.zeros_like(accepted))
    assert rejected["abstained_tumour"] == rejected["abstained_no_tumour"] == 3
    assert rejected["sensitivity_accepted"] is rejected["specificity_accepted"] is None
