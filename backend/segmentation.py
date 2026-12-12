"""Serve the E10 Figshare U-Net pilot on a single decoded MRI slice."""

from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from src.models.future_work import UNet


CHECKPOINT_NAME = "figshare_unet.pt"
PREPROCESSING = {"image_size": 224, "figshare_percentile": 99.5}
INPUT_SIZE = 96


def png_data(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")


def load_unet(directory):
    path = directory / CHECKPOINT_NAME
    if not path.is_file():
        return None
    model = UNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def segmentation_overlay(model, image):
    # Match the 224-pixel preprocessing, area downsampling, and logit threshold used in E10.
    inputs = F.interpolate(image[None], size=(INPUT_SIZE, INPUT_SIZE), mode="area")
    mask = model(inputs) >= 0
    visible = F.interpolate(mask.float(), size=image.shape[-2:], mode="nearest")[0, 0].numpy()
    grayscale = (image[0].numpy() * 255).astype(np.uint8)
    overlay = np.empty((*visible.shape, 4), dtype=np.uint8)
    overlay[..., :3] = (26, 184, 237)
    overlay[..., 3] = (visible * 255).astype(np.uint8)
    opacity = 0.55 * visible[..., None]
    composite = grayscale[..., None] * (1 - opacity) + overlay[..., :3] * opacity
    return {
        "base_png_base64": png_data(grayscale),
        "mask_png_base64": png_data(overlay),
        "overlay_png_base64": png_data(composite.astype(np.uint8)),
        "mask_present": bool(mask.any()),
    }
