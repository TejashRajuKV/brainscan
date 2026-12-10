"""Unit tests for CustomCNN architecture, raw logits, and seed reproducibility."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.cnn import build_custom_cnn, count_parameters
from src.training.seed import set_seed


def test_custom_cnn_shapes_and_raw_logits() -> None:
    for num_classes in (3, 4):
        model = build_custom_cnn(num_classes=num_classes, in_channels=1)
        x = torch.randn(4, 1, 224, 224)
        logits = model(x)
        assert logits.shape == (4, num_classes)
        # Ensure output is raw logits (not softmax probabilities summing to 1)
        row_sums = torch.softmax(logits, dim=1).sum(dim=1)
        assert torch.allclose(row_sums, torch.ones(4), atol=1e-5)
        assert not torch.allclose(logits.sum(dim=1), torch.ones(4), atol=1e-3)
        assert not any(isinstance(m, nn.Softmax) for m in model.modules())
        assert hasattr(model, "last_conv_block")

        total, trainable = count_parameters(model)
        assert total > 100_000
        assert total == trainable


def test_custom_cnn_backward_pass() -> None:
    model = build_custom_cnn(num_classes=3, in_channels=1)
    x = torch.randn(2, 1, 224, 224)
    y = torch.tensor([0, 2], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_seed_reproducibility() -> None:
    set_seed(42)
    m1 = build_custom_cnn(num_classes=3, in_channels=1)
    x1 = torch.randn(2, 1, 224, 224)
    out1 = m1(x1)

    set_seed(42)
    m2 = build_custom_cnn(num_classes=3, in_channels=1)
    x2 = torch.randn(2, 1, 224, 224)
    out2 = m2(x2)

    assert torch.allclose(x1, x2)
    assert torch.allclose(out1, out2)
