"""Training and single-pass test evaluation for Kaggle Brain MRI modern architectures."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import BrainMRIDataset
from src.data.preprocessing import build_transforms, get_or_compute_norm_stats
from src.explainability.medcam_xai import generate_batch_explanations
from src.models.cnn import benchmark_latency_ms, count_parameters
from src.models.kaggle_models import (
    build_kaggle_model,
    freeze_backbone_layers,
    list_kaggle_models,
    split_backbone_head_params,
    unfreeze_all_layers,
)
from src.training.seed import set_seed
from src.training.train_cnn import (
    _derive_split_tag,
    compute_classification_metrics,
    run_epoch,
    select_device,
)
from src.utils.config import get_env_metadata, get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, sha256_file, write_json


def _build_optimizer(
    model: nn.Module,
    model_name: str,
    lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    backbone_params, head_params = split_backbone_head_params(model, model_name)
    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(lr) * float(backbone_lr_mult)})
    if head_params:
        groups.append({"params": head_params, "lr": float(lr)})
    if not groups:
        groups.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": float(lr)})
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay))


def train_and_evaluate_kaggle(
    config_path: str | Path,
    model_name_override: str | None = None,
    split_file_override: str | Path | None = None,
    fold_override: int | None = None,
    seed: int = 42,
    max_epochs_override: int | None = None,
    batch_size_override: int | None = None,
    pretrained_override: bool | None = None,
    freeze_backbone_override: bool | None = None,
    checkpoint_path_override: str | Path | None = None,
    out_dir: str | Path = "results",
    checkpoint_dir: str | Path = "checkpoints",
    device_arg: str = "auto",
    smoke_test: bool = False,
    run_medcam: bool = False,
    medcam_backend: str | None = None,
    medcam_samples: int | None = None,
    validation_only: bool = False,
    margin_crop: float = 0.0,
) -> dict[str, Any]:
    """Train a Kaggle model config with early stopping and single-pass test evaluation."""
    set_seed(seed)
    cfg = load_config(config_path)
    root = get_project_root()
    device = select_device(device_arg)

    dataset_name = str(cfg.get("dataset", "kaggle"))
    split_file = split_file_override or cfg.get("split_file", "data/manifests/splits_kaggle_grouped_clean.csv")
    fold = int(fold_override if fold_override is not None else cfg.get("fold", 0))

    mcfg = dict(cfg["model"])
    tcfg = dict(cfg["training"])
    xcfg = dict(cfg.get("explainability", {}))

    model_name = str(model_name_override or mcfg["name"])
    in_channels = int(mcfg.get("in_channels", 3))
    pretrained = bool(mcfg.get("pretrained", True)) if pretrained_override is None else bool(pretrained_override)
    freeze_backbone = (
        bool(mcfg.get("freeze_backbone", False))
        if freeze_backbone_override is None
        else bool(freeze_backbone_override)
    )
    dropout = float(mcfg.get("dropout", 0.2))
    variant = str(mcfg.get("variant", "tiny"))

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
    manifest_path = manifests_dir / "dataset_manifest.csv"
    split_path = resolve_path(split_file, root)
    out_root = ensure_dir(resolve_path(out_dir, root))
    ckpt_root = ensure_dir(resolve_path(checkpoint_dir, root))

    class_names = list(cfg["datasets"][dataset_name]["classes"])
    num_classes = len(class_names)

    mean, std = get_or_compute_norm_stats(split_path, fold=fold, config_path=config_path)
    train_tf = build_transforms("train", in_channels=in_channels, mean=mean, std=std, margin_crop=margin_crop)
    val_tf = build_transforms("val", in_channels=in_channels, mean=mean, std=std, margin_crop=margin_crop)

    smoke_tr_cap = 64 if smoke_test else None
    smoke_eval_cap = 32 if smoke_test else None

    train_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="train",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        transform=train_tf,
        max_samples=smoke_tr_cap,
        subset_seed=seed,
    )
    val_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="val",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        transform=val_tf,
        max_samples=smoke_eval_cap,
        subset_seed=seed,
    )

    batch_size = int(batch_size_override or tcfg["batch_size"])
    num_workers = int(tcfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_kaggle_model(
        model_name=model_name,
        num_classes=num_classes,
        in_channels=in_channels,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        checkpoint_path=checkpoint_path_override,
        variant=variant,
    ).to(device)

    lr = float(tcfg["lr"])
    backbone_lr_mult = float(tcfg.get("backbone_lr_mult", 0.25))
    weight_decay = float(tcfg.get("weight_decay", 1e-2))
    head_warmup_epochs = 0 if (freeze_backbone or smoke_test) else int(tcfg.get("head_warmup_epochs", 0))

    max_epochs = 1 if smoke_test else int(max_epochs_override or tcfg["max_epochs"])
    patience = int(tcfg.get("patience", 7))

    if head_warmup_epochs > 0 and not freeze_backbone:
        freeze_backbone_layers(model, model_name)

    optimizer = _build_optimizer(model, model_name, lr=lr, backbone_lr_mult=backbone_lr_mult, weight_decay=weight_decay)
    scheduler_epochs = max(1, max_epochs - head_warmup_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=scheduler_epochs)

    class_weights_list: list[float] | None = None
    weight_tensor: torch.Tensor | None = None
    if bool(tcfg.get("use_class_weights", True)):
        counts = np.bincount(np.asarray(train_ds.label_ids), minlength=num_classes).astype(np.float64)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
        class_weights_list = [float(w) for w in weights]
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and bool(tcfg.get("amp", True))))

    split_tag = _derive_split_tag(split_path)
    run_id = f"{dataset_name}_{model_name}_{split_tag}_s{seed}_f{fold}"
    ckpt_path = ckpt_root / f"{run_id}_best.pt"

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        if head_warmup_epochs > 0 and not freeze_backbone and epoch == head_warmup_epochs + 1:
            unfreeze_all_layers(model)
            optimizer = _build_optimizer(
                model, model_name, lr=lr, backbone_lr_mult=backbone_lr_mult, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, max_epochs - head_warmup_epochs)
            )
            print(f"[{run_id}] Unfroze full backbone at epoch {epoch}")

        tr_loss, tr_f1, _, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer, scaler=scaler)
        val_loss, val_f1, _, _, _ = run_epoch(model, val_loader, loss_fn, device, optimizer=None)
        if epoch > head_warmup_epochs:
            scheduler.step()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(tr_loss),
                "train_macro_f1": float(tr_f1),
                "val_loss": float(val_loss),
                "val_macro_f1": float(val_f1),
            }
        )
        print(
            f"[{run_id}] Epoch {epoch:02d}/{max_epochs} | "
            f"tr_loss={tr_loss:.4f} tr_f1={tr_f1:.4f} | val_loss={val_loss:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_epoch = int(epoch)
            no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "split_sha256": sha256_file(split_path),
                    "fold": fold,
                    "seed": seed,
                    "margin_crop": margin_crop,
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "class_names": class_names,
                    "norm_mean": mean,
                    "norm_std": std,
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"[{run_id}] Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch}, val_f1={best_val_f1:.4f})"
                )
                break

    if validation_only:
        return {"model": model_name, "checkpoint": str(ckpt_path),
                "best_epoch": best_epoch, "validation_macro_f1": best_val_f1,
                "margin_crop": margin_crop}

    # Load best checkpoint before single-pass test evaluation
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    test_tf = build_transforms("test", in_channels=in_channels, mean=mean, std=std, margin_crop=margin_crop)
    test_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="test",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        transform=test_tf,
        max_samples=smoke_eval_cap,
        subset_seed=seed,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loss, _, y_test, test_probs, test_ids = run_epoch(model, test_loader, loss_fn, device, optimizer=None)
    test_metrics = compute_classification_metrics(y_test, test_probs, class_names)
    test_metrics["test_loss"] = float(test_loss)

    total_params, trainable_params = count_parameters(model)
    latency_ms = benchmark_latency_ms(
        model, device=device, in_channels=in_channels, image_size=int(cfg["preprocessing"]["image_size"])
    )
    ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    pred_dir = ensure_dir(out_root / "predictions")
    pred_path = pred_dir / f"{run_id}.csv"
    import pandas as pd

    pred_df = pd.DataFrame(
        {
            "image_id": test_ids,
            "true": y_test.tolist(),
            "pred": test_probs.argmax(axis=1).tolist(),
        }
    )
    for idx, cname in enumerate(class_names):
        pred_df[f"prob_{cname}"] = test_probs[:, idx]
    pred_df.to_csv(pred_path, index=False)

    medcam_records: list[dict[str, Any]] = []
    if run_medcam:
        backend = str(medcam_backend or xcfg.get("backend", "gcam"))
        n_maps = int(medcam_samples if medcam_samples is not None else (4 if smoke_test else xcfg.get("num_samples", 8)))
        medcam_dir = out_root / "figures" / "medcam" / run_id
        medcam_records = generate_batch_explanations(
            model=model,
            model_name=model_name,
            dataset=test_ds,
            class_names=class_names,
            out_dir=medcam_dir,
            backend=backend,
            layer=xcfg.get("layer"),
            num_samples=n_maps,
            margin_crop=margin_crop,
        )

    metrics_dir = ensure_dir(out_root / "metrics")
    metrics_path = metrics_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "dataset": dataset_name,
        "model": model_name,
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "split_file": str(split_path.name),
        "split_sha256": sha256_file(split_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "margin_crop": margin_crop,
        "split_tag": split_tag,
        "fold": fold,
        "seed": int(seed),
        "device": str(device),
        "smoke_test": smoke_test,
        "environment": get_env_metadata(),
        "config": cfg,
        "norm_stats_train_only": {"mean": mean, "std": std},
        "class_names": class_names,
        "class_weights_train_only": class_weights_list,
        "model_stats": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "checkpoint_size_mb": round(ckpt_size_mb, 4),
            "inference_ms_batch1": round(latency_ms, 4),
        },
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "history": history,
        "test_metrics": test_metrics,
        "predictions_csv": str(pred_path),
        "medcam_overlays": medcam_records,
    }
    write_json(payload, metrics_path)
    print(
        f"[{run_id}] Test acc={test_metrics['accuracy']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f} bal_acc={test_metrics['balanced_accuracy']:.4f} "
        f"ECE={test_metrics['ece_15']:.4f} -> {metrics_path}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Kaggle modern architectures.")
    parser.add_argument("--config", default=None, help="Model YAML config path (default: configs/<model>.yaml).")
    parser.add_argument("--model", choices=list_kaggle_models(), default=None, help="Optional model name.")
    parser.add_argument("--split-file", default=None, help="Optional split CSV override.")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch_size override.")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights.")
    parser.add_argument("--freeze-backbone", action="store_true", help="Train only the classifier head.")
    parser.add_argument("--checkpoint-path", default=None, help="Optional initial weights .pt path.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-epoch subset sanity check.")
    parser.add_argument("--run-medcam", action="store_true", help="Generate MedCAM overlays after test eval.")
    parser.add_argument("--medcam-backend", default=None, choices=["gcam", "gcam++", "gbp", "ggcam"])
    parser.add_argument("--medcam-samples", type=int, default=None)
    args = parser.parse_args()

    if args.config is None and args.model is None:
        parser.error("Provide at least one of --config or --model.")

    cfg_path = args.config or f"configs/{args.model}.yaml"
    train_and_evaluate_kaggle(
        config_path=cfg_path,
        model_name_override=args.model,
        split_file_override=args.split_file,
        fold_override=args.fold,
        seed=args.seed,
        max_epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        pretrained_override=False if args.no_pretrained else None,
        freeze_backbone_override=True if args.freeze_backbone else None,
        checkpoint_path_override=args.checkpoint_path,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        device_arg=args.device,
        smoke_test=bool(args.smoke_test),
        run_medcam=bool(args.run_medcam),
        medcam_backend=args.medcam_backend,
        medcam_samples=args.medcam_samples,
    )


if __name__ == "__main__":
    main()
