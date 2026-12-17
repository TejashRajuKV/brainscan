"""Unified model factory for all 7 Kaggle Brain MRI architectures.

Supports:
  - cnn (4-stage CustomCNN baseline)
  - resnet18 (ImageNet-pretrained ResNet18)
  - mobilenetv2 (ImageNet-pretrained MobileNetV2)
  - convnextv2_tiny (ConvNeXt V2-Tiny with Global Response Normalization)
  - medvit_v2 (MedViT V2 with KAN blocks & Dilated Neighborhood Attention)
  - mobilenetv4_conv_medium (MobileNetV4-Conv-Medium)
  - dinov3_convnext_tiny (DINOv3 ConvNeXt-Tiny self-supervised foundation backbone)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
from torchvision import models as tv_models

from src.models.cnn import build_custom_cnn
from src.models.medvit_v2 import build_medvit_v2


@dataclass(frozen=True)
class KaggleModelSpec:
    """Metadata describing a supported Kaggle classification architecture."""

    name: str
    family: str
    timm_name: str | None
    fallback_timm_name: str | None
    default_cam_layer: str
    classifier_prefixes: tuple[str, ...]
    gated_hf: bool = False


KAGGLE_MODEL_SPECS: dict[str, KaggleModelSpec] = {
    "cnn": KaggleModelSpec(
        name="cnn",
        family="cnn",
        timm_name=None,
        fallback_timm_name=None,
        default_cam_layer="blocks.3.conv",
        classifier_prefixes=("head.",),
    ),
    "resnet18": KaggleModelSpec(
        name="resnet18",
        family="torchvision",
        timm_name=None,
        fallback_timm_name=None,
        default_cam_layer="layer4",
        classifier_prefixes=("fc.",),
    ),
    "mobilenetv2": KaggleModelSpec(
        name="mobilenetv2",
        family="torchvision",
        timm_name=None,
        fallback_timm_name=None,
        default_cam_layer="features.18",
        classifier_prefixes=("classifier.",),
    ),
    "convnextv2_tiny": KaggleModelSpec(
        name="convnextv2_tiny",
        family="timm",
        timm_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
        fallback_timm_name="convnextv2_tiny",
        default_cam_layer="stages.3",
        classifier_prefixes=("head.",),
    ),
    "medvit_v2": KaggleModelSpec(
        name="medvit_v2",
        family="medvit_v2",
        timm_name=None,
        fallback_timm_name=None,
        default_cam_layer="last_feature_layer",
        classifier_prefixes=("head.",),
    ),
    "mobilenetv4_conv_medium": KaggleModelSpec(
        name="mobilenetv4_conv_medium",
        family="timm",
        timm_name="mobilenetv4_conv_medium.e500_r256_in1k",
        fallback_timm_name="mobilenetv4_conv_medium",
        default_cam_layer="blocks.4",
        classifier_prefixes=("classifier.",),
    ),
    "dinov3_convnext_tiny": KaggleModelSpec(
        name="dinov3_convnext_tiny",
        family="timm",
        timm_name="convnext_tiny.dinov3_lvd1689m",
        fallback_timm_name=None,
        default_cam_layer="stages.3",
        classifier_prefixes=("head.",),
        gated_hf=True,
    ),
}


def list_kaggle_models() -> list[str]:
    """Return canonical names of all registered Kaggle model architectures."""
    return list(KAGGLE_MODEL_SPECS.keys())


def _get_spec(model_name: str) -> KaggleModelSpec:
    key = model_name.lower().strip()
    if key not in KAGGLE_MODEL_SPECS:
        raise ValueError(
            f"Unknown Kaggle model '{model_name}'. Supported: {list_kaggle_models()}"
        )
    return KAGGLE_MODEL_SPECS[key]


def get_classifier_param_names(model: nn.Module, model_name: str) -> set[str]:
    """Return parameter names belonging to the final classification head."""
    spec = _get_spec(model_name)
    matched = {
        pname
        for pname, _ in model.named_parameters()
        if any(pname.startswith(prefix) for prefix in spec.classifier_prefixes)
    }
    if matched:
        return matched

    last_linear_name: str | None = None
    for mname, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last_linear_name = mname
    if last_linear_name is None:
        return set()
    return {
        pname
        for pname, _ in model.named_parameters()
        if pname == f"{last_linear_name}.weight" or pname == f"{last_linear_name}.bias"
    }


def freeze_backbone_layers(model: nn.Module, model_name: str) -> set[str]:
    """Freeze all non-classifier parameters while keeping the classification head trainable."""
    head_params = get_classifier_param_names(model, model_name)
    if not head_params:
        raise RuntimeError(f"Could not locate classifier head parameters for '{model_name}'")
    for pname, param in model.named_parameters():
        param.requires_grad = pname in head_params
    return head_params


def unfreeze_all_layers(model: nn.Module) -> None:
    """Enable gradient updates across all model parameters."""
    for param in model.parameters():
        param.requires_grad = True


def split_backbone_head_params(
    model: nn.Module,
    model_name: str,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Separate trainable parameters into (backbone_params, head_params)."""
    head_names = get_classifier_param_names(model, model_name)
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if pname in head_names:
            head_params.append(param)
        else:
            backbone_params.append(param)
    return backbone_params, head_params


def get_default_cam_layer(model_name: str, model: nn.Module | None = None) -> str:
    """Return and optionally validate the target 4D feature layer for MedCAM."""
    key = model_name.lower().strip()
    layer_name = _get_spec(key).default_cam_layer

    if model is not None:
        modules = dict(model.named_modules())
        if layer_name not in modules:
            raise ValueError(
                f"Default CAM layer '{layer_name}' not found in model '{model_name}'. "
                f"Available top-level modules: {[n for n, _ in model.named_children()]}"
            )
    return layer_name


def _load_checkpoint_weights(model: nn.Module, checkpoint_path: str | Path) -> None:
    ckpt_file = Path(checkpoint_path)
    state: Any = torch.load(ckpt_file, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format in {ckpt_file}")

    model_state = model.state_dict()
    filtered = {
        k: v
        for k, v in state.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    model.load_state_dict(filtered, strict=False)


def _create_torchvision_model(
    model_name: str,
    num_classes: int,
    in_channels: int,
    pretrained: bool,
    dropout: float,
) -> nn.Module:
    if in_channels != 3:
        raise ValueError(f"Torchvision pretrained model '{model_name}' requires in_channels=3, got {in_channels}")

    if model_name == "resnet18":
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = tv_models.resnet18(weights=weights)
        in_features = int(net.fc.in_features)
        net.fc = nn.Sequential(nn.Dropout(p=float(dropout)), nn.Linear(in_features, int(num_classes)))  # type: ignore[assignment]
        return net

    if model_name == "mobilenetv2":
        weights = tv_models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        net = tv_models.mobilenet_v2(weights=weights)
        last_linear = net.classifier[1]
        in_features = int(last_linear.in_features)  # type: ignore[arg-type]
        net.classifier = nn.Sequential(nn.Dropout(p=float(dropout)), nn.Linear(in_features, int(num_classes)))
        return net

    raise ValueError(f"Unsupported torchvision model '{model_name}'")


def _create_timm_model(
    spec: KaggleModelSpec,
    num_classes: int,
    in_channels: int,
    pretrained: bool,
    dropout: float,
) -> nn.Module:
    assert spec.timm_name is not None
    try:
        return timm.create_model(
            spec.timm_name,
            pretrained=pretrained,
            num_classes=int(num_classes),
            in_chans=int(in_channels),
            drop_rate=float(dropout),
        )
    except Exception as exc:
        msg = str(exc).lower()
        is_auth_error = any(
            tok in msg for tok in ("401", "403", "gated", "authorized", "token", "access")
        )
        if spec.gated_hf and pretrained and is_auth_error:
            raise RuntimeError(
                f"Failed to download gated pretrained weights for '{spec.timm_name}' from Hugging Face. "
                "To use pretrained DINOv3 weights: "
                "1) Accept the Meta DINOv3 license on https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m, "
                "2) Run `huggingface-cli login` or set `export HF_TOKEN=hf_...`, "
                "or run with `--no-pretrained` / `--checkpoint-path`."
            ) from exc

        if spec.fallback_timm_name is not None and spec.fallback_timm_name != spec.timm_name:
            return timm.create_model(
                spec.fallback_timm_name,
                pretrained=pretrained,
                num_classes=int(num_classes),
                in_chans=int(in_channels),
                drop_rate=float(dropout),
            )
        raise


def build_kaggle_model(
    model_name: str,
    num_classes: int = 4,
    in_channels: int = 3,
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_backbone: bool = False,
    checkpoint_path: str | Path | None = None,
    variant: str = "tiny",
) -> nn.Module:
    """Instantiate one of the 7 registered Kaggle architectures returning raw logits."""
    spec = _get_spec(model_name)

    if spec.family == "cnn":
        model: nn.Module = build_custom_cnn(
            num_classes=int(num_classes),
            in_channels=int(in_channels),
            dropout=float(dropout),
        )
        if checkpoint_path is not None:
            _load_checkpoint_weights(model, checkpoint_path)
    elif spec.family == "torchvision":
        model = _create_torchvision_model(
            model_name=spec.name,
            num_classes=int(num_classes),
            in_channels=int(in_channels),
            pretrained=bool(pretrained),
            dropout=float(dropout),
        )
        if checkpoint_path is not None:
            _load_checkpoint_weights(model, checkpoint_path)
    elif spec.family == "medvit_v2":
        model = build_medvit_v2(
            variant=variant,
            num_classes=int(num_classes),
            in_channels=int(in_channels),
            dropout=float(dropout),
            checkpoint_path=checkpoint_path,
        )
    else:
        model = _create_timm_model(
            spec=spec,
            num_classes=int(num_classes),
            in_channels=int(in_channels),
            pretrained=bool(pretrained),
            dropout=float(dropout),
        )
        if checkpoint_path is not None:
            _load_checkpoint_weights(model, checkpoint_path)

    if freeze_backbone:
        freeze_backbone_layers(model, spec.name)

    return model
