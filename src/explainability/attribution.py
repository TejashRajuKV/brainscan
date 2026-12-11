"""Grad-CAM and sliding-window occlusion for held-out MRI images."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


def resize_heatmaps(maps: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    maps = F.interpolate(maps[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
    maps = maps - maps.amin(dim=(-2, -1), keepdim=True)
    return maps / maps.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


@torch.enable_grad()
def gradcam(
    model: nn.Module, layer: nn.Module, images: torch.Tensor, *, targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    features = []

    def capture(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        features.append(output)

    hook = layer.register_forward_hook(capture)
    try:
        logits = model(images.detach().requires_grad_(True))
        predicted = logits.argmax(dim=1, keepdim=True) if targets is None else targets.reshape(-1, 1).to(logits.device)
        activations = features[0]
        gradients, = torch.autograd.grad(logits.gather(1, predicted).sum(), activations)
        weights = gradients.mean(dim=(-2, -1), keepdim=True)
        heat = (weights * activations).sum(dim=1).relu().detach()
    finally:
        hook.remove()
    return resize_heatmaps(heat, images.shape[-2:]).cpu(), logits.detach().softmax(1).cpu(), heat.shape[-2:]


def mask_scores(heat: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    if not mask.any():
        raise ValueError("Tumour mask is empty")
    total = float(heat.sum())
    selected = (heat >= 0.5 * heat.max()) & (heat > 0)
    return {
        "energy_inside": float(heat[mask].sum()) / total if total else 0.0,
        "iou": float((selected & mask).sum()) / float((selected | mask).sum()),
        "pointing_hit": float(total > 0 and mask.flatten()[heat.argmax()].item()),
    }


@torch.inference_mode()
def occlusion(
    model: nn.Module, image: torch.Tensor, normalize: Callable[[torch.Tensor], torch.Tensor], target: int, device: torch.device,
    patch: int = 32, stride: int = 16, batch_size: int = 32,
) -> torch.Tensor:
    height, width = image.shape[-2:]
    if not 0 < stride <= patch <= min(height, width):
        raise ValueError("Expected 0 < stride <= patch <= image dimensions")

    def starts(length: int) -> list[int]:
        return sorted(set(range(0, length - patch + 1, stride)) | {length - patch})

    positions = [(y, x) for y in starts(height) for x in starts(width)]
    base = model(normalize(image)[None].to(device)).softmax(1)[0, target].cpu()
    attribution = torch.zeros(height, width)
    counts = torch.zeros_like(attribution)
    fill = image.mean()

    for start in range(0, len(positions), batch_size):
        batch_positions = positions[start:start + batch_size]
        occluded = []
        for y, x in batch_positions:
            sample = image.clone()
            sample[:, y:y + patch, x:x + patch] = fill
            occluded.append(normalize(sample))
        changes = base - model(torch.stack(occluded).to(device)).softmax(1)[:, target].cpu()
        for (y, x), change in zip(batch_positions, changes):
            attribution[y:y + patch, x:x + patch] += change
            counts[y:y + patch, x:x + patch] += 1
    return attribution / counts
