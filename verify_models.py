"""Verify released weights on CPU using a local image or synthetic input."""
import argparse
from pathlib import Path

import torch

from src.data.preprocessing import build_transforms, load_grayscale_01, resize_224
from src.models.checkpoints import SEEDS, seed_checkpoint
from src.models.kaggle_models import build_kaggle_model, list_kaggle_models


@torch.inference_mode()
def verify(name, image, seed=42):
    ck = torch.load(seed_checkpoint(name, seed), map_location="cpu", weights_only=True)
    if ck["model_name"] != name:
        raise ValueError(f"Unexpected checkpoint for {name}")
    cfg = ck["config"]["model"]
    channels = cfg["in_channels"]
    model = build_kaggle_model(name, num_classes=4, in_channels=channels,
                               pretrained=False, dropout=cfg["dropout"])
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    transform = build_transforms("test", in_channels=channels,
                                 mean=ck["norm_mean"], std=ck["norm_std"])
    p = model(transform(image.clone()).unsqueeze(0)).softmax(dim=1)
    if p.shape != (1, 4) or not torch.isfinite(p).all():
        raise ValueError(f"Invalid output for {name}")
    return ck["class_names"][p.argmax().item()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list_kaggle_models(), help="Check only this model")
    parser.add_argument("--image", type=Path, help="Use a local MRI image instead of the default input")
    parser.add_argument("--all-seeds", action="store_true", help="Verify all three study checkpoints per model")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sample = Path(__file__).resolve().parent / "Kaggle_Dataset/Training/glioma/Tr-gl_1022.jpg"
    path = args.image or (sample if sample.is_file() else None)
    if path is None:
        print("Using synthetic input for a smoke test. No accuracy is measured.")
        image = torch.linspace(0, 1, 224 * 224).reshape(1, 224, 224)
    else:
        print(f"Using {path} for research only.")
        image = torch.from_numpy(resize_224(load_grayscale_01(path))).unsqueeze(0)
    for name in [args.model] if args.model else list_kaggle_models():
        for seed in SEEDS if args.all_seeds else (42,):
            label = verify(name, image, seed)
            print(f"PASS {name} seed {seed}" + (f" | {label}" if path else ""))


if __name__ == "__main__":
    main()
