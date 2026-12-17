"""MedCAM (M3d-Cam) Explainable AI wrapper for BrainScan AI Kaggle models & CustomCNN."""

from __future__ import annotations

import argparse
import copy
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medcam import medcam

from src.data.dataset import BrainMRIDataset
from src.data.preprocessing import build_transforms, crop_margin, get_or_compute_norm_stats
from src.models.kaggle_models import build_kaggle_model, get_default_cam_layer
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, write_json


def inject_medcam(
    model: nn.Module,
    model_name: str,
    backend: str = "gcam",
    layer: str | None = None,
    output_dir: str | Path | None = None,
    save_maps: bool = False,
    label: str | int = "best",
) -> nn.Module:
    """Deep-copy `model` and inject MedCAM hooks without mutating the caller's instance."""
    model_copy = copy.deepcopy(model)
    model_copy.eval()
    # Grad-CAM / MedCAM requires gradient flow through the target feature layer even for linear probes
    for param in model_copy.parameters():
        param.requires_grad_(True)

    target_layer = layer or get_default_cam_layer(model_name, model_copy)
    out_dir_path = Path(output_dir) if output_dir is not None else Path("results/figures/medcam")
    if save_maps:
        ensure_dir(out_dir_path)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using a non-full backward hook")
        injected = medcam.inject(
            model_copy,
            output_dir=str(out_dir_path),
            backend=backend,
            layer=target_layer,
            label=label,
            save_maps=save_maps,
            return_attention=True,
            replace=False,
        )
    return injected


def _extract_logits_and_attention(output: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(output, tuple) and len(output) >= 2:
        logits, attn = output[0], output[1]
    else:
        raise RuntimeError(
            "Expected MedCAM-injected model with `return_attention=True` to return `(logits, attention)`."
        )
    if logits is None or attn is None:
        raise RuntimeError("MedCAM returned None for logits or attention map.")
    return logits, attn


def generate_medcam_map(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    backend: str = "gcam",
    layer: str | None = None,
) -> dict[str, Any]:
    """Generate a normalized `[0, 1]` `(H, W)` MedCAM attention map for a single image tensor."""
    if input_tensor.ndim == 3:
        x = input_tensor.unsqueeze(0)
    elif input_tensor.ndim == 4 and input_tensor.shape[0] == 1:
        x = input_tensor
    else:
        raise ValueError(f"Expected (C, H, W) or (1, C, H, W) input_tensor, got shape {tuple(input_tensor.shape)}")

    device = next(model.parameters()).device
    x = x.to(device).detach().clone()
    x.requires_grad_(True)

    target_layer = layer or get_default_cam_layer(model_name, model)
    label_arg: str | int = int(target_class) if target_class is not None else "best"
    injected = inject_medcam(
        model=model,
        model_name=model_name,
        backend=backend,
        layer=target_layer,
        save_maps=False,
        label=label_arg,
    )
    injected.eval()

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using a non-full backward hook")
        raw_out = injected(x)

    logits, attn = _extract_logits_and_attention(raw_out)
    probs = F.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
    pred_class = int(probs.argmax())
    pred_prob = float(probs[pred_class])

    attn_t = attn.detach().float()
    if attn_t.ndim == 2:
        attn_t = attn_t.unsqueeze(0).unsqueeze(0)
    elif attn_t.ndim == 3:
        attn_t = attn_t.unsqueeze(0)
    if attn_t.shape[-2:] != x.shape[-2:]:
        attn_t = F.interpolate(attn_t, size=x.shape[-2:], mode="bilinear", align_corners=False)

    heatmap = attn_t[0, 0].cpu().numpy().astype(np.float32)
    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)
    hmin = float(heatmap.min())
    hmax = float(heatmap.max())
    if hmax > hmin:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    return {
        "heatmap": np.clip(heatmap, 0.0, 1.0).astype(np.float32),
        "pred_class": pred_class,
        "pred_prob": pred_prob,
        "probs": probs,
        "layer": target_layer,
        "backend": backend,
    }


def save_medcam_overlay(
    gray_image_01: np.ndarray,
    heatmap_01: np.ndarray,
    out_path: str | Path,
    title: str = "",
    pred_label: str = "",
    true_label: str = "",
    confidence: float | None = None,
    input_label: str = "Original MRI",
) -> Path:
    """Save a 3-panel figure showing the model's MRI view, heatmap, and overlay."""
    out_file = Path(out_path)
    ensure_dir(out_file.parent)

    img = np.asarray(gray_image_01, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=0 if img.shape[0] in (1, 3) else 2)
    imin, imax = float(img.min()), float(img.max())
    if imax > imin:
        img = (img - imin) / (imax - imin)
    else:
        img = np.zeros_like(img, dtype=np.float32)

    hmap = np.clip(np.asarray(heatmap_01, dtype=np.float32), 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=150)
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(input_label + (f" (True: {true_label})" if true_label else ""))
    axes[0].axis("off")

    axes[1].imshow(hmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("MedCAM Attention")
    axes[1].axis("off")

    axes[2].imshow(img, cmap="gray")
    axes[2].imshow(hmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    pred_txt = pred_label if pred_label else "Prediction"
    if confidence is not None:
        pred_txt = f"{pred_txt} ({confidence:.1%})"
    axes[2].set_title(f"Overlay: {pred_txt}")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def generate_batch_explanations(
    model: nn.Module,
    model_name: str,
    dataset: BrainMRIDataset,
    class_names: list[str],
    out_dir: str | Path,
    backend: str = "gcam",
    layer: str | None = None,
    num_samples: int = 8,
    margin_crop: float = 0.0,
) -> list[dict[str, Any]]:
    """Generate stratified MedCAM overlays across classes for a dataset split."""
    out_root = ensure_dir(Path(out_dir))

    # Pick stratified indices across classes up to num_samples
    by_class: dict[int, list[int]] = {}
    for idx, lbl_id in enumerate(dataset.label_ids):
        by_class.setdefault(int(lbl_id), []).append(idx)

    selected: list[int] = []
    pos = 0
    while len(selected) < min(int(num_samples), len(dataset)):
        added = False
        for cid in sorted(by_class.keys()):
            if pos < len(by_class[cid]):
                selected.append(by_class[cid][pos])
                added = True
                if len(selected) >= min(int(num_samples), len(dataset)):
                    break
        if not added:
            break
        pos += 1

    records: list[dict[str, Any]] = []
    for idx in selected:
        tensor, label_id, image_id = dataset[idx]
        display_gray = dataset._load_224_array(idx)
        if margin_crop:
            display_gray = crop_margin(torch.from_numpy(display_gray).unsqueeze(0), margin_crop)[0].numpy()
        res = generate_medcam_map(
            model=model,
            model_name=model_name,
            input_tensor=tensor,
            backend=backend,
            layer=layer,
        )
        pred_cls = int(res["pred_class"])
        pred_name = class_names[pred_cls] if pred_cls < len(class_names) else str(pred_cls)
        true_name = class_names[int(label_id)] if int(label_id) < len(class_names) else str(label_id)
        out_png = out_root / f"{image_id}_{backend}.png"
        save_medcam_overlay(
            gray_image_01=display_gray,
            heatmap_01=res["heatmap"],
            out_path=out_png,
            title=f"{model_name} | {backend} ({res['layer']}) | {image_id}",
            pred_label=pred_name,
            true_label=true_name,
            confidence=float(res["pred_prob"]),
            input_label="Cropped MRI (model input)" if margin_crop else "Original MRI",
        )
        records.append(
            {
                "image_id": image_id,
                "true_label": true_name,
                "pred_label": pred_name,
                "pred_prob": float(res["pred_prob"]),
                "layer": res["layer"],
                "backend": backend,
                "overlay_path": str(out_png),
            }
        )

    write_json({"model": model_name, "backend": backend, "samples": records}, out_root / "medcam_index.json")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MedCAM XAI overlays for Kaggle models.")
    parser.add_argument("--config", default=None, help="Optional model YAML config path.")
    parser.add_argument("--model", required=True, help="Model name.")
    parser.add_argument(
        "--split-file",
        default="data/manifests/splits_kaggle_unique_clean.csv",
        help="Frozen split CSV path.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint .pt path.")
    parser.add_argument("--backend", default="gcam", choices=["gcam", "gcam++", "gbp", "ggcam"])
    parser.add_argument("--layer", default=None, help="Optional layer override for MedCAM.")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--out-dir", default=None, help="Output directory for overlay PNGs.")
    parser.add_argument("--pretrained", action="store_true", help="Load pretrained weights when no checkpoint given.")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_config(args.config) if args.config else load_config("configs/base.yaml")
    model_name = args.model.strip().lower()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else {}
    if checkpoint.get("model_name", model_name) != model_name:
        parser.error(f"Checkpoint is for {checkpoint['model_name']!r}, expected {model_name!r}.")
    class_names = list(checkpoint.get("class_names", cfg["datasets"]["kaggle"]["classes"]))
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)

    model_cfg = cfg.get("model", {}) | checkpoint.get("config", {}).get("model", {})
    in_channels = int(model_cfg.get("in_channels", 1 if model_name == "cnn" else 3))
    margin_crop = float(checkpoint.get("margin_crop", 0.0))
    if "norm_mean" in checkpoint and "norm_std" in checkpoint:
        mean, std = checkpoint["norm_mean"], checkpoint["norm_std"]
    else:
        mean, std = get_or_compute_norm_stats(args.split_file, fold=args.fold)
    tf = build_transforms("test", in_channels=in_channels, mean=mean, std=std, margin_crop=margin_crop)
    ds = BrainMRIDataset(
        manifest_path=manifests_dir / "dataset_manifest.csv",
        split_path=args.split_file,
        split=args.split,
        fold=args.fold,
        dataset_filter="kaggle",
        cache_dir=cfg["paths"]["cache_224"],
        transform=tf,
    )
    model = build_kaggle_model(
        model_name=model_name,
        num_classes=len(class_names),
        in_channels=in_channels,
        pretrained=bool(args.pretrained and args.checkpoint is None),
        dropout=float(model_cfg.get("dropout", 0.2)),
        variant=str(model_cfg.get("variant", "tiny")),
    )
    if args.checkpoint:
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        model.load_state_dict(state, strict=True)
    out_dir = args.out_dir or str(root / "results/figures/medcam" / model_name)
    records = generate_batch_explanations(
        model=model,
        model_name=model_name,
        dataset=ds,
        class_names=class_names,
        out_dir=out_dir,
        backend=args.backend,
        layer=args.layer,
        num_samples=args.num_samples,
        margin_crop=margin_crop,
    )
    print(f"Generated {len(records)} MedCAM overlays -> {out_dir}")


if __name__ == "__main__":
    main()
