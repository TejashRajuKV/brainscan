"""Build study classifiers and identify the layers used for explanations."""

from typing import Any

from torch import nn
from torchvision import models

from src.models.cnn import build_custom_cnn


def build_classifier(config: dict[str, Any], classes: int, *, pretrained: bool = True) -> nn.Module:
    name = config["name"]
    if name == "cnn":
        return build_custom_cnn(
            num_classes=classes, in_channels=config["in_channels"], channels=config["channels"],
            double_conv=config["double_conv"], dropout=config["dropout"],
        )
    if name == "resnet18":
        weights = models.ResNet18_Weights[config["weights"]] if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(model.fc.in_features, classes))
        return model
    if name == "mobilenetv2":
        weights = models.MobileNet_V2_Weights[config["weights"]] if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
        return model
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights[config["weights"]] if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
        return model
    raise ValueError(f"Unknown model {name!r}")


def transfer_head(model: nn.Module) -> nn.Module:
    if isinstance(model, models.ResNet):
        return model.fc
    if isinstance(model, (models.MobileNetV2, models.EfficientNet)):
        return model.classifier
    raise TypeError(f"No transfer head for {type(model).__name__}")


def cam_layer(model: nn.Module) -> nn.Module:
    if isinstance(model, models.ResNet):
        return model.layer4[-1]
    if isinstance(model, (models.MobileNetV2, models.EfficientNet)):
        return model.features[-1]
    return model.last_conv_block
