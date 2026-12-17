"""Tests for all 7 Kaggle architectures (cnn, resnet18, mobilenetv2, ConvNeXt V2, MedViT V2, MobileNetV4, DINOv3) and MedCAM."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.data.preprocessing import build_transforms
from src.explainability import medcam_xai
from src.explainability.medcam_xai import generate_medcam_map
from src.models.kaggle_models import build_kaggle_model, list_kaggle_models
from src.models.medvit_v2 import DilatedNeighborhoodAttention2d, KANLinear

MODEL_CHANNELS: list[tuple[str, int]] = [
    (name, 1 if name == "cnn" else 3) for name in list_kaggle_models()
]


@pytest.mark.parametrize("model_name,in_channels", MODEL_CHANNELS)
def test_kaggle_model_forward_backward_and_freeze(model_name: str, in_channels: int) -> None:
    model = build_kaggle_model(
        model_name=model_name,
        num_classes=4,
        in_channels=in_channels,
        pretrained=False,
        dropout=0.1,
        freeze_backbone=False,
    )
    x = torch.randn(2, in_channels, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    assert not any(isinstance(m, nn.Softmax) for m in model.modules())

    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 3], dtype=torch.long))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)

    frozen_model = build_kaggle_model(
        model_name=model_name,
        num_classes=4,
        in_channels=in_channels,
        pretrained=False,
        freeze_backbone=True,
    )
    total_params = sum(p.numel() for p in frozen_model.parameters())
    trainable_params = sum(p.numel() for p in frozen_model.parameters() if p.requires_grad)
    assert 0 < trainable_params < total_params


def test_architecture_specific_components() -> None:
    convnext_v2 = build_kaggle_model("convnextv2_tiny", num_classes=4, in_channels=3, pretrained=False)
    grn_modules = [
        mod
        for _, mod in convnext_v2.named_modules()
        if "globalresponsenorm" in type(mod).__name__.lower() or "grn" in type(mod).__name__.lower()
    ]
    assert len(grn_modules) > 0, "ConvNeXt V2-Tiny must include Global Response Normalization modules."

    medvit = build_kaggle_model("medvit_v2", num_classes=4, in_channels=3, pretrained=False)
    assert any(isinstance(mod, KANLinear) for mod in medvit.modules())
    assert any(isinstance(mod, DilatedNeighborhoodAttention2d) for mod in medvit.modules())


@pytest.mark.parametrize("model_name,in_channels", MODEL_CHANNELS)
def test_medcam_end_to_end_across_models(model_name: str, in_channels: int) -> None:
    model = build_kaggle_model(
        model_name=model_name,
        num_classes=4,
        in_channels=in_channels,
        pretrained=False,
        freeze_backbone=True,
    )

    x = torch.randn(1, in_channels, 224, 224)
    res = generate_medcam_map(model=model, model_name=model_name, input_tensor=x, backend="gcam")
    heatmap = res["heatmap"]
    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert 0 <= res["pred_class"] < 4
    assert 0.0 <= res["pred_prob"] <= 1.0


def test_cropped_medcam_overlay_uses_model_input(tmp_path, monkeypatch) -> None:
    crop = 0.15
    scan = torch.zeros((1, 32, 32))
    scan[:, 5:13, 12:21] = 1.0
    model_input = build_transforms("test", mean=0.0, std=1.0, margin_crop=crop)(scan)

    class SampleDataset:
        label_ids = [0]

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return model_input, 0, "sample"

        def _load_224_array(self, index):
            return scan[0].numpy()

    def make_heatmap(*, input_tensor, **kwargs):
        return {"heatmap": input_tensor[0].numpy(), "pred_class": 0, "pred_prob": 1.0, "layer": "conv"}

    rendered = []
    monkeypatch.setattr(medcam_xai, "generate_medcam_map", make_heatmap)
    monkeypatch.setattr(medcam_xai, "save_medcam_overlay", lambda **kwargs: rendered.append(kwargs))
    medcam_xai.generate_batch_explanations(
        model=nn.Identity(), model_name="cnn", dataset=SampleDataset(),
        class_names=["glioma"], out_dir=tmp_path, margin_crop=crop,
    )

    assert len(rendered) == 1
    overlay = rendered[0]
    torch.testing.assert_close(torch.from_numpy(overlay["gray_image_01"]), model_input[0])
    assert overlay["input_label"] == "Cropped MRI (model input)"
