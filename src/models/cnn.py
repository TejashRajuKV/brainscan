"""Custom CNN architecture (Section 7.1) for BrainScan AI."""

from __future__ import annotations

import time
from typing import Sequence

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv3x3(pad=1)->BN->ReLU [->Conv3x3(pad=1)->BN->ReLU] -> MaxPool2."""

    def __init__(self, in_ch: int, out_ch: int, double_conv: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if double_conv:
            layers.extend(
                [
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
        self.conv = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x))


class CustomCNN(nn.Module):
    """4-stage CNN with global average pooling returning raw logits (no softmax)."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256),
        double_conv: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 channel stages, got {channels}")

        blocks: list[ConvBlock] = []
        prev_c = in_channels
        for c in channels:
            blocks.append(ConvBlock(prev_c, int(c), double_conv=double_conv))
            prev_c = int(c)

        self.blocks = nn.ModuleList(blocks)
        # Expose final conv block (before pool) for Grad-CAM compatibility
        self.last_conv_block = self.blocks[-1].conv
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(channels[-1]), int(num_classes)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.gap(x)
        return self.head(x)


def build_custom_cnn(
    num_classes: int,
    in_channels: int = 1,
    channels: Sequence[int] = (32, 64, 128, 256),
    double_conv: bool = True,
    dropout: float = 0.4,
) -> CustomCNN:
    """Factory helper for CustomCNN."""
    return CustomCNN(
        num_classes=num_classes,
        in_channels=in_channels,
        channels=channels,
        double_conv=double_conv,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def benchmark_latency_ms(
    model: nn.Module,
    device: torch.device,
    in_channels: int = 1,
    image_size: int = 224,
    warmup: int = 10,
    runs: int = 50,
) -> float:
    """Measure batch-1 inference latency in milliseconds after warm-up."""
    model.eval()
    x = torch.randn(1, in_channels, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
    return float((t1 - t0) * 1000.0 / runs)
