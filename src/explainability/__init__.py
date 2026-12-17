"""Explainability utilities (MedCAM wrapper and visualization helpers)."""

from src.explainability.medcam_xai import (
    generate_batch_explanations,
    generate_medcam_map,
    inject_medcam,
    save_medcam_overlay,
)

__all__ = [
    "inject_medcam",
    "generate_medcam_map",
    "save_medcam_overlay",
    "generate_batch_explanations",
]
