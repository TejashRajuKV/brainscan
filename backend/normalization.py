"""Optional foreground intensity matching before checkpoint-specific transforms."""
import numpy as np
import torch

# Median foreground mean and SD of the 2,035 training slices, in 8-bit units.
REFERENCE = (71.69374056049672, 34.074356148617596)


def normalize_foreground(image):
    pixels = np.rint(image.numpy()[0] * 255).clip(0, 255).astype(float)
    mask = pixels > 10
    values = pixels[mask]
    if values.size < 2 or values.std() < 1e-6:
        return image
    mean, std = REFERENCE
    pixels[mask] = (values - values.mean()) / values.std() * std + mean
    return torch.from_numpy(pixels.clip(0, 255).astype('float32') / 255).unsqueeze(0)
