from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.robustness.run_e08 import SWEEPS, perturb
from src.evaluation.compare import group_intervals
from src.explainability.attribution import gradcam, mask_scores, occlusion
from src.models.classifiers import build_classifier, cam_layer, transfer_head
from src.training.train_cnn import run_epoch
from src.utils.config import load_config


@pytest.mark.parametrize("name", ["resnet18", "mobilenetv2"])
def test_transfer_head_preserves_frozen_backbone_and_produces_cam(name: str) -> None:
    model = build_classifier(load_config(Path(f"configs/{name}.yaml"))["model"], 3, pretrained=False)
    model.requires_grad_(False)
    head = transfer_head(model)
    head.requires_grad_(True)
    batch_norm = next(layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d))
    stats = batch_norm.running_mean.clone()
    images = torch.rand(2, 3, 32, 32)
    loader = DataLoader([(image, index, str(index)) for index, image in enumerate(images)], batch_size=2)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
    original_weights = next(head.parameters()).clone()
    run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), optimizer, frozen_head=head)
    assert torch.equal(stats, batch_norm.running_mean)
    assert not torch.equal(original_weights, next(head.parameters()))

    maps, probabilities, _ = gradcam(model.eval(), cam_layer(model), images)
    assert maps.shape == (2, 32, 32)
    assert torch.isfinite(maps).all()
    assert probabilities.shape == (2, 3)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2))


def test_mask_scoring_occlusion_and_corruptions() -> None:
    heat = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    mask = heat.bool()
    assert mask_scores(heat, mask) == {"energy_inside": 1.0, "iou": 1.0, "pointing_hit": 1.0}
    assert mask_scores(torch.zeros_like(heat), mask) == {"energy_inside": 0.0, "iou": 0.0, "pointing_hit": 0.0}

    image = torch.rand(1, 33, 34)
    model = nn.Sequential(nn.Flatten(), nn.Linear(33 * 34, 3)).eval()
    impact = occlusion(model, image, nn.Identity(), target=1, device=torch.device("cpu"))
    assert impact.shape == image.shape[-2:]
    assert torch.isfinite(impact).all()  # Window coverage includes the far edge.

    for method, levels in SWEEPS.items():
        corrupted = perturb(image, method, levels[-1], seed=42)
        assert corrupted.shape == image.shape
        assert (0 <= corrupted).all() and (corrupted <= 1).all()
        assert torch.equal(corrupted, perturb(image, method, levels[-1], seed=42))


def test_identical_models_have_zero_paired_bootstrap_deltas() -> None:
    cohort = pd.DataFrame({
        "true": [0, 0, 1, 1], "pred": [0, 0, 0, 1], "transfer": [0, 0, 0, 1],
        "group": ["a", "a", "b", "c"],
    })
    limits = group_intervals(cohort, 2, draws=50, seed=42, columns=("pred", "transfer"))
    np.testing.assert_array_equal(limits, np.zeros((2, 2)))
