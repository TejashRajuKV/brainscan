"""Run fixed-checkpoint robustness sweeps on frozen held-out images."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from src.evaluation.study import load_study_checkpoint
from src.training.train_cnn import select_device
from src.utils.config import resolve_path
from src.utils.io import sha256_file, write_json

SWEEPS = {
    "noise": (0.01, 0.03, 0.05, 0.10),
    "brightness": (0.05, 0.10, 0.20, 0.35),
    "contrast": (0.05, 0.10, 0.20, 0.35),
    "blur": (0.5, 1.0, 2.0, 3.0),
    "jpeg": (90, 70, 45, 20),
    "rotation": (2, 5, 10, 20),
}


def perturb(image: torch.Tensor, method: str, strength: float, seed: int) -> torch.Tensor:
    direction = -1 if seed % 2 else 1
    if method == "clean":
        return image
    if method == "noise":
        rng = torch.Generator().manual_seed(seed)
        return (image + torch.randn(image.shape, generator=rng) * strength).clamp(0, 1)
    if method == "brightness":
        return F.adjust_brightness(image, 1 + direction * strength)
    if method == "contrast":
        return F.adjust_contrast(image, 1 + direction * strength)
    if method == "blur":
        return F.gaussian_blur(image, [2 * int(np.ceil(3 * strength)) + 1] * 2, [strength] * 2)
    if method == "rotation":
        return F.rotate(image, direction * strength, interpolation=InterpolationMode.BILINEAR)
    if method == "jpeg":
        buffer = BytesIO()
        F.to_pil_image(image).save(buffer, format="JPEG", quality=int(strength))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return F.to_tensor(compressed.convert("L"))
    raise ValueError(f"Unknown perturbation: {method}")


class PerturbedTest(Dataset):
    def __init__(self, checkpoint, method: str, strength: float) -> None:
        self.checkpoint = checkpoint
        self.method = method
        self.strength = strength

    def __len__(self) -> int:
        return len(self.checkpoint.test)

    def __getitem__(self, index: int):
        image, label, image_id = self.checkpoint.test[index]
        seed = self.checkpoint.metadata["seed"] * 10007 + index
        return self.checkpoint.normalize(perturb(image, self.method, self.strength, seed)), label, image_id


@torch.inference_mode()
def evaluate(checkpoint, device: torch.device, batch_size: int, method: str, strength: float) -> dict:
    truth, predictions = [], []
    for images, labels, _ in DataLoader(PerturbedTest(checkpoint, method, strength), batch_size=batch_size):
        truth.extend(labels.tolist())
        predictions.extend(checkpoint.model(images.to(device)).argmax(dim=1).cpu().tolist())
    return {
        "macro_f1": f1_score(truth, predictions, labels=range(len(checkpoint.metadata["class_names"])),
                             average="macro", zero_division=0),
        "accuracy": float(np.mean(np.array(truth) == np.array(predictions))),
        "n_images": len(truth),
    }


def run(checkpoint: Path, output: Path, device: torch.device, batch_size: int, methods: list[str]) -> None:
    study = load_study_checkpoint(checkpoint, device)
    clean = evaluate(study, device, batch_size, "clean", 0)
    rows = [{"method": "clean", "severity": 0, "strength": 0, "macro_f1_delta": 0, **clean}]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for method in methods:
        values = [clean["macro_f1"]]
        for severity, strength in enumerate(SWEEPS[method], start=1):
            scores = evaluate(study, device, batch_size, method, strength)
            delta = scores["macro_f1"] - clean["macro_f1"]
            rows.append({"method": method, "severity": severity, "strength": strength,
                         "macro_f1_delta": delta, **scores})
            values.append(scores["macro_f1"])
        axes[0].plot(range(len(values)), values, marker="o", label=method)
        axes[1].plot(range(len(values)), np.array(values) - clean["macro_f1"], marker="o", label=method)
        print(f"Finished {method} sweep", flush=True)

    for axis in axes:
        axis.set(xlabel="Severity level", xticks=range(5))
        axis.grid(alpha=0.25)
    axes[0].set(ylabel="Macro-F1", ylim=(0, 1))
    axes[1].set(ylabel="Change from clean macro-F1")
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].legend()
    fig.suptitle(f"{study.metadata['dataset']} · {study.metadata['config']['model']['name']}")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "robustness.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "robustness.csv", index=False)
    write_json({
        "checkpoint_sha256": sha256_file(checkpoint), "split_sha256": study.metadata["split_sha256"],
        "dataset": study.metadata["dataset"], "fold": study.metadata["fold"], "seed": study.metadata["seed"],
        "model": study.metadata["config"]["model"]["name"],
    }, output / "run.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--method", choices=SWEEPS, action="append")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    path = resolve_path(args.checkpoint)
    output = resolve_path(args.output or f"results/robustness/{path.stem}")
    run(path, output, select_device(args.device), args.batch_size, args.method or list(SWEEPS))


if __name__ == "__main__":
    main()
