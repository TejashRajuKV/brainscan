"""Run E10 segmentation, E11 reconstruction OOD, E12 augmentation, or a small ViT pilot."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from skimage import data as skimage_data
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset

from experiments.run_image_screen import CONTROLS
from src.data.dataset import BrainMRIDataset
from src.data.preprocessing import load_grayscale_01, resize_224
from src.evaluation.study import MANIFESTS, STUDY_SPLITS, frozen_split, study_manifest
from src.models.cnn import build_custom_cnn
from src.models.future_work import Autoencoder, Diffusion, SmallVisionTransformer, UNet
from src.training.seed import set_seed
from src.training.train_cnn import select_device
from src.utils.config import get_env_metadata, resolve_path
from src.utils.io import ensure_dir, write_json


class StudyImages(Dataset):
    def __init__(self, images, size, masks=None, mask_root=None):
        self.images, self.size = images, size
        self.masks, self.mask_root = masks, mask_root

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, target, image_id = self.images[index]
        image = F.interpolate(image.unsqueeze(0), size=self.size, mode="area").squeeze(0)
        if self.masks is not None:
            path = resolve_path(self.masks.loc[image_id], self.mask_root)
            with Image.open(path) as mask:
                mask = np.asarray(mask.convert("L").resize((self.size, self.size), Image.Resampling.NEAREST))
            target = torch.from_numpy(mask > 0).float().unsqueeze(0)
        return image, torch.as_tensor(target)


def fit(model, train, val, loss, args, device):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(args.seed)
    best_loss, best_weights = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        for x, y in DataLoader(train, batch_size=32, shuffle=True, generator=generator):
            optimizer.zero_grad()
            loss(model, x.to(device), y.to(device)).backward()
            optimizer.step()
        if val is None:
            print(f"Epoch {epoch + 1}/{args.epochs} completed", flush=True)
            continue
        model.eval()
        with torch.no_grad():
            val_loss = sum(
                float(loss(model, x.to(device), y.to(device))) * len(x)
                for x, y in DataLoader(val, batch_size=32)
            ) / len(val)
        if val_loss < best_loss:
            best_loss, best_weights = val_loss, deepcopy(model.state_dict())
        print(f"Epoch {epoch + 1}/{args.epochs} validation loss {val_loss:.5f}", flush=True)
    if val is not None:
        if best_weights is None:
            raise ValueError("Training did not produce a finite validation loss.")
        model.load_state_dict(best_weights)
    return model.eval()


@torch.inference_mode()
def score_classes(model, test, device):
    labels, guesses = [], []
    for x, y in DataLoader(test, batch_size=32):
        labels.extend(y.tolist())
        guesses.extend(model(x.to(device)).argmax(1).cpu().tolist())
    return {"accuracy": accuracy_score(labels, guesses),
            "macro_f1": f1_score(labels, guesses, labels=[0, 1, 2], average="macro", zero_division=0)}


@torch.inference_mode()
def score_masks(model, test, device):
    dice, iou = [], []
    for x, y in DataLoader(test, batch_size=32):
        truth = y.to(device).bool().flatten(1)
        prediction = model(x.to(device)).flatten(1) >= 0
        intersection = (truth & prediction).sum(1)
        union = (truth | prediction).sum(1)
        combined = truth.sum(1) + prediction.sum(1)
        dice.extend(torch.where(combined > 0, 2 * intersection / combined, 1).tolist())
        iou.extend(torch.where(union > 0, intersection / union, 1).tolist())
    return {"mean_slice_dice": float(np.mean(dice)), "mean_slice_iou": float(np.mean(iou))}


@torch.inference_mode()
def reconstruction_errors(model, images, device):
    scores = []
    for x, _ in DataLoader(images, batch_size=32):
        x = x.to(device)
        scores.extend((model(x) - x).square().flatten(1).mean(1).cpu().tolist())
    return np.asarray(scores)


def score_ood(model, val, test, device):
    controls = Path(skimage_data.__file__).parent
    pixels = torch.tensor(np.stack([
        resize_224(load_grayscale_01(controls / name, "figshare"), image_size=32)
        for name in CONTROLS
    ])).unsqueeze(1)
    synthetic_controls = TensorDataset(pixels, torch.zeros(len(pixels)))
    threshold = float(np.quantile(reconstruction_errors(model, val, device), 0.95, method="higher"))
    real = reconstruction_errors(model, test, device)
    ood = reconstruction_errors(model, synthetic_controls, device)
    return {
        "validation_threshold": threshold, "mri_rejected": int((real > threshold).sum()),
        "non_mri_rejected": int((ood > threshold).sum()), "n_non_mri_controls": len(ood),
        "ood_auroc": roc_auc_score([0] * len(real) + [1] * len(ood), np.r_[real, ood]),
    }


def class_loss(model, x, y):
    return F.cross_entropy(model(x), y)


def segmentation_loss(model, x, y):
    logits = model(x)
    predicted = logits.sigmoid().flatten(1)
    truth = y.flatten(1)
    overlap = 2 * (predicted * truth).sum(1)
    dice = (overlap + 1) / (predicted.sum(1) + truth.sum(1) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + 1 - dice.mean()


def run(args):
    set_seed(args.seed)
    device = select_device(args.device)
    split, digest = frozen_split(STUDY_SPLITS["figshare"])
    segmentation = args.experiment == "e10"
    size = 96 if segmentation else 32
    masks = study_manifest("figshare")["mask_path"] if segmentation else None
    train, val, test = partitions = [
        StudyImages(
            BrainMRIDataset(
                MANIFESTS / "dataset_manifest.csv", split, partition, fold=args.fold,
                dataset_filter="figshare", cache_dir=args.cache_dir, max_samples=args.limit, subset_seed=args.seed,
            ),
            size, masks, args.mask_root,
        ) for partition in ("train", "val", "test")
    ]
    if segmentation:
        model = fit(UNet(), train, val, segmentation_loss, args, device)
        metrics = score_masks(model, test, device)
    elif args.experiment == "e11":
        model = fit(Autoencoder(), train, val, lambda m, x, y: F.mse_loss(m(x), x), args, device)
        metrics = score_ood(model, val, test, device)
    elif args.experiment == "vit":
        model = fit(SmallVisionTransformer(3), train, val, class_loss, args, device)
        metrics = score_classes(model, test, device)
    else:
        architecture = Autoencoder if args.experiment == "e12-vae" else Diffusion
        generator = fit(architecture(3), train, None, lambda m, x, y: m.conditional_loss(x, y), args, device)
        synthetic_labels = torch.arange(args.generated, device=device) % 3
        with torch.inference_mode():
            samples = torch.cat([generator.sample(batch).cpu() for batch in synthetic_labels.split(32)])
        # The matched classifier arms use identical initialization and the same number of examples.
        sampling = torch.Generator().manual_seed(args.seed)
        train_labels = torch.tensor(train.images.label_ids)
        indices_by_class = [torch.where(train_labels == label)[0] for label in range(3)]
        if any(len(indices) == 0 for indices in indices_by_class):
            raise ValueError("Training partition must contain all three tumour classes.")
        indices = [
            candidates[int(torch.randint(len(candidates), (1,), generator=sampling))]
            for candidates in (indices_by_class[label] for label in synthetic_labels.cpu().tolist())
        ]
        sampled_x, sampled_y = zip(*(train[int(index)] for index in indices))
        controls = TensorDataset(torch.stack(sampled_x), torch.tensor(sampled_y))
        augmented = TensorDataset(samples, synthetic_labels.cpu())
        fitted = {}
        for name, supplement in (("real_resample_control", controls), ("synthetic_augmentation", augmented)):
            set_seed(args.seed)
            classifier = build_custom_cnn(num_classes=3, channels=(16, 32, 64, 64))
            fitted[name] = fit(classifier, ConcatDataset((train, supplement)), val, class_loss, args, device)
        metrics = {name: score_classes(model, test, device) for name, model in fitted.items()}
        metrics["synthetic_train_samples"] = len(augmented)
        model = fitted["synthetic_augmentation"]
    result = {
        "experiment": args.experiment, "dataset": "figshare", "split_sha256": digest,
        "fold": args.fold, "seed": args.seed, "epochs": args.epochs, "smoke": args.limit is not None,
        "input_size": size, "device": str(device), "environment": get_env_metadata(),
        "split_counts": dict(zip(("train", "val", "test"), map(len, partitions), strict=True)),
        "metrics": metrics,
    }
    output = ensure_dir(args.output)
    name = f"{args.experiment}_f{args.fold}_s{args.seed}" + ("_smoke" if args.limit else "")
    if args.experiment.startswith("e12-"):
        torch.save(generator.state_dict(), output / f"{name}_generator.pt")
        torch.save(fitted["real_resample_control"].state_dict(), output / f"{name}_control.pt")
    torch.save(model.state_dict(), output / f"{name}.pt")
    write_json(result, output / f"{name}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e10", "e11", "e12-vae", "e12-diffusion", "vit"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, help="Project root containing the manifest mask paths.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/future-work"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--generated", type=int, default=300)
    parser.add_argument("--limit", type=int, help="Cap samples per partition for a smoke test.")
    args = parser.parse_args()
    if min(args.epochs, args.generated) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Epochs, generated samples and the optional smoke limit must be positive.")
    print(run(args))
