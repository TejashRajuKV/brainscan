"""YAML-driven classifier training and held-out evaluation."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.data.dataset import BrainMRIDataset
from src.data.kaggle_linked import NAME as LINKED_SPLIT, validate_linked_split
from src.data.preprocessing import build_transforms, get_or_compute_norm_stats
from src.models.classifiers import build_classifier, transfer_head
from src.models.cnn import benchmark_latency_ms, build_custom_cnn, count_parameters
from src.training.checkpoint import capture_random_state, restore_random_state, save_checkpoint
from src.training.seed import set_seed
from src.utils.config import get_env_metadata, get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, sha256_file, write_json


def compute_ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected Calibration Error with uniform confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Multiclass Brier score (mean squared error between probabilities and one-hot labels)."""
    one_hot = np.eye(num_classes, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute all Section 8 evaluation metrics from raw probabilities and true labels."""
    num_classes = len(class_names)
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=cast(Any, 0)))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=cast(Any, 0)))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    prec_raw, rec_raw, f1_raw, sup_raw = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=cast(Any, 0)
    )
    prec = np.asarray(prec_raw, dtype=float)
    rec = np.asarray(rec_raw, dtype=float)
    f1_c = np.asarray(f1_raw, dtype=float)
    sup = np.asarray(sup_raw, dtype=int)
    per_class = {
        cname: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1_c[i]),
            "support": int(sup[i]),
        }
        for i, cname in enumerate(class_names)
    }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), cm_row_sum, out=np.zeros_like(cm, dtype=np.float64), where=cm_row_sum > 0)

    roc_auc_ovr: float | None = None
    if len(np.unique(y_true)) == num_classes:
        roc_auc_ovr = float(roc_auc_score(y_true, probs, multi_class="ovr"))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": bal_acc,
        "roc_auc_ovr": roc_auc_ovr,
        "brier_score": compute_brier(probs, y_true, num_classes),
        "ece_15": compute_ece(probs, y_true, bins=15),
        "per_class": per_class,
        "confusion_matrix_counts": cm.tolist(),
        "confusion_matrix_row_norm": cm_norm.tolist(),
        "n_samples": int(len(y_true)),
    }


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    frozen_head: nn.Module | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, list[str]]:
    """Run one training or evaluation epoch with raw logits and optional CUDA AMP."""
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and frozen_head is not None:
        model.eval()
        frozen_head.train()

    losses: list[torch.Tensor] = []
    batch_sizes: list[int] = []
    all_y: list[int] = []
    all_probs: list[torch.Tensor] = []
    all_ids: list[str] = []

    use_cuda_amp = device.type == "cuda" and scaler is not None and scaler.is_enabled()
    metric_device = "cpu" if device.type == "privateuseone" else device

    with torch.set_grad_enabled(is_train):
        for x, y, img_ids in loader:
            all_y.extend(y.tolist())
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type="cuda", enabled=use_cuda_amp):
                logits = model(x)
                loss = loss_fn(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if use_cuda_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            # DirectML shares system memory and benefits from draining each batch.
            all_probs.append(F.softmax(logits.detach().float(), dim=1).to(metric_device))
            losses.append(loss.detach().to(metric_device))
            batch_sizes.append(len(y))
            all_ids.extend(img_ids)

    y_arr = np.asarray(all_y, dtype=np.int64)
    prob_arr = torch.cat(all_probs).cpu().numpy()
    loss_values = torch.stack(losses).cpu().tolist()
    total_loss = sum(float(value) * size for value, size in zip(loss_values, batch_sizes))
    macro_f1 = float(f1_score(y_arr, prob_arr.argmax(axis=1), average="macro", zero_division=cast(Any, 0)))
    return total_loss / len(y_arr), macro_f1, y_arr, prob_arr, all_ids


def _derive_split_tag(split_file: str | Path) -> str:
    stem = Path(split_file).stem
    for prefix in ("splits_figshare_", "splits_kaggle_", "splits_"):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def run_overfit_check(
    cfg: dict[str, Any],
    dataset_name: str,
    split_file: str | Path,
    fold: int,
    seed: int,
    n_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    """Phase 4 acceptance test: verify CustomCNN can overfit 64 training images to near 100%."""
    set_seed(seed)
    root = get_project_root()
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
    manifest_path = manifests_dir / "dataset_manifest.csv"
    class_names = list(cfg["datasets"][dataset_name]["classes"])
    in_channels = int(cfg["model"]["in_channels"])

    mean, std = get_or_compute_norm_stats(split_file, fold=fold)
    # Deterministic transform for rapid overfit sanity check on training split only
    det_tf = build_transforms("val", in_channels=in_channels, mean=mean, std=std)
    ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_file,
        split="train",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        image_size=int(cfg["preprocessing"]["image_size"]),
        percentile=float(cfg["preprocessing"]["figshare_percentile"]),
        transform=det_tf,
        max_samples=n_samples,
        subset_seed=seed,
    )
    loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=True, num_workers=0)

    mcfg = cfg["model"]
    model = build_custom_cnn(
        num_classes=len(class_names),
        in_channels=in_channels,
        channels=mcfg["channels"],
        double_conv=bool(mcfg["double_conv"]),
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()

    final_acc = 0.0
    final_f1 = 0.0
    final_loss = 0.0
    for epoch in range(1, 51):
        loss, f1, y_arr, prob_arr, _ = run_epoch(model, loader, loss_fn, device, optimizer=optimizer)
        acc = float((prob_arr.argmax(axis=1) == y_arr).mean())
        final_acc, final_f1, final_loss = acc, f1, loss
        if epoch == 1 or epoch % 10 == 0 or acc >= 0.99:
            print(f"[Overfit {len(ds)} imgs] Epoch {epoch:02d} | loss={loss:.4f} acc={acc:.4f} macro_f1={f1:.4f}")
        if acc >= 0.99 and f1 >= 0.99:
            break

    return {
        "n_samples": len(ds),
        "final_loss": final_loss,
        "final_accuracy": final_acc,
        "final_macro_f1": final_f1,
    }


def train_and_evaluate(
    config_path: str | Path = "configs/cnn.yaml",
    dataset_name: str = "figshare",
    split_file: str | Path = "data/manifests/splits_figshare_patient_demo.csv",
    fold: int = 0,
    seed: int = 42,
    max_epochs_override: int | None = None,
    out_dir: str | Path = "results",
    checkpoint_dir: str | Path = "checkpoints",
    device_arg: str = "auto",
    resume_training: bool = False,
) -> dict[str, Any]:
    """Select by validation macro-F1, then evaluate the chosen checkpoint once."""
    fold, seed = int(fold), int(seed)
    set_seed(seed)
    cfg = load_config(config_path)
    root = get_project_root()
    device = select_device(device_arg)

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
    manifest_path = manifests_dir / "dataset_manifest.csv"
    split_path = resolve_path(split_file, root)
    if split_path.name == LINKED_SPLIT:
        if dataset_name != "kaggle" or fold != 0:
            raise ValueError("Linked split requires Kaggle fold 0")
        validate_linked_split(manifests_dir, split_path)
    out_root = ensure_dir(resolve_path(out_dir, root))
    ckpt_root = ensure_dir(resolve_path(checkpoint_dir, root))

    class_names = list(cfg["datasets"][dataset_name]["classes"])
    num_classes = len(class_names)
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    in_channels = int(mcfg["in_channels"])

    # Three-channel pretrained models use fixed ImageNet statistics.
    mean, std = (
        get_or_compute_norm_stats(split_path, fold=fold, config_path=config_path)
        if in_channels == 1 else (None, None)
    )
    train_tf = build_transforms("train", in_channels=in_channels, mean=mean, std=std)
    val_tf = build_transforms("val", in_channels=in_channels, mean=mean, std=std)

    train_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="train",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        image_size=int(cfg["preprocessing"]["image_size"]),
        percentile=float(cfg["preprocessing"]["figshare_percentile"]),
        transform=train_tf,
    )
    val_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="val",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        image_size=int(cfg["preprocessing"]["image_size"]),
        percentile=float(cfg["preprocessing"]["figshare_percentile"]),
        transform=val_tf,
    )

    batch_size = int(tcfg["batch_size"])
    num_workers = int(tcfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Class weights computed strictly from training split labels only
    class_weights_list: list[float] | None = None
    weight_tensor: torch.Tensor | None = None
    if dataset_name == "figshare" and bool(tcfg.get("use_class_weights_figshare", True)):
        counts = np.bincount(np.asarray(train_ds.label_ids), minlength=num_classes).astype(np.float64)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
        class_weights_list = [float(w) for w in weights]
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    max_epochs = int(max_epochs_override if max_epochs_override is not None else tcfg["max_epochs"])
    head_epochs = int(tcfg.get("head_epochs", 0))
    if not 0 <= head_epochs < max_epochs:
        raise ValueError("Expected 0 <= head_epochs < max_epochs")

    patience = int(tcfg["patience"])
    split_sha256 = sha256_file(split_path)
    split_tag = _derive_split_tag(split_path)
    run_id = f"{dataset_name}_{mcfg['name']}_{split_tag}_s{seed}_f{fold}"
    ckpt_path = ckpt_root / f"{run_id}_best.pt"
    latest_path = ckpt_root / f"{run_id}_latest.pt"
    identity = {
        "config": cfg, "dataset": dataset_name, "split_file": split_path.name,
        "split_sha256": split_sha256, "fold": fold, "seed": seed,
        "max_epochs": max_epochs, "device": str(device), "manifest_sha256": sha256_file(manifest_path),
    }
    recovered = None
    if resume_training and latest_path.is_file():
        recovered = torch.load(latest_path, map_location="cpu", weights_only=True)
        if recovered["identity"] != identity:
            raise ValueError(f"Saved training settings differ from this run: {latest_path}")

    model = build_classifier(mcfg, num_classes, pretrained=recovered is None and tcfg.get("pretrained", True)).to(device)
    head = transfer_head(model) if head_epochs else None

    def configure_optimizer(train_head: bool):
        model.requires_grad_(not train_head)
        if train_head:
            head.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            head.parameters() if train_head else model.parameters(),
            lr=float(tcfg["head_lr"] if train_head else tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        scheduler = None
        if head is not None and not train_head:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs - head_epochs)
        return optimizer, scheduler

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and bool(tcfg.get("amp", True))))
    best_val_f1 = -1.0
    best_epoch = 0
    best_checkpoint = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    first_epoch = 1
    train_head = head is not None and (recovered is None or recovered["epoch"] <= head_epochs)
    optimizer, scheduler = configure_optimizer(train_head)
    if recovered is not None:
        model.load_state_dict(recovered["model"])
        optimizer.load_state_dict(recovered["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(recovered["scheduler"])
        scaler.load_state_dict(recovered["scaler"])
        best_checkpoint = recovered["best"]
        best_val_f1 = best_checkpoint["best_val_macro_f1"]
        best_epoch = best_checkpoint["best_epoch"]
        no_improve = recovered["no_improve"]
        history = recovered["history"]
        first_epoch = recovered["epoch"] + 1
        if recovered["finished_training"]:
            first_epoch = max_epochs + 1
        restore_random_state(recovered["random_state"], device)
        print(f"[{run_id}] Restored completed epoch {recovered['epoch']} from {latest_path}", flush=True)
        del recovered

    for epoch in range(first_epoch, max_epochs + 1):
        if head is not None and epoch == head_epochs + 1:
            model.load_state_dict(best_checkpoint["state_dict"])
            optimizer, scheduler = configure_optimizer(False)
            no_improve = 0

        frozen_head = head if epoch <= head_epochs else None
        epoch_start = perf_counter()
        tr_loss, tr_f1, _, _, _ = run_epoch(
            model, train_loader, loss_fn, device, optimizer=optimizer, scaler=scaler, frozen_head=frozen_head,
        )
        val_loss, val_f1, _, _, _ = run_epoch(model, val_loader, loss_fn, device, optimizer=None)
        stage = "head" if frozen_head is not None else "finetune" if head is not None else "train"
        history.append(
            {
                "epoch": epoch,
                "stage": stage,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": tr_loss,
                "train_macro_f1": tr_f1,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "train_validation_seconds": perf_counter() - epoch_start,
            }
        )
        print(
            f"[{run_id}] Epoch {epoch:02d}/{max_epochs} | "
            f"tr_loss={tr_loss:.4f} tr_f1={tr_f1:.4f} | val_loss={val_loss:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            best_checkpoint = {
                "state_dict": {
                    name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()
                },
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "class_names": class_names,
                "norm_mean": mean,
                "norm_std": std,
                "config": cfg,
                "dataset": dataset_name,
                "split_file": split_path.name,
                "split_sha256": split_sha256,
                "fold": fold,
                "seed": seed,
            }
            save_checkpoint(ckpt_path, best_checkpoint)
        else:
            no_improve += 1

        early_stop = epoch > head_epochs and no_improve >= patience
        if scheduler is not None and not early_stop:
            scheduler.step()
        if resume_training:
            save_checkpoint(latest_path, {
                "identity": identity,
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict(),
                "best": best_checkpoint,
                "no_improve": no_improve,
                "history": history,
                "finished_training": early_stop or epoch == max_epochs,
                "random_state": capture_random_state(device),
            })
        if early_stop:
            print(f"[{run_id}] Early stopping at epoch {epoch} (best epoch {best_epoch}, val_f1={best_val_f1:.4f})")
            break

    # Publish the restored best model and evaluate it on the frozen test split.
    if best_checkpoint is None:
        raise RuntimeError(f"No finite validation result was produced for {run_id}")
    save_checkpoint(ckpt_path, best_checkpoint)
    model.load_state_dict(best_checkpoint["state_dict"])
    model.eval()

    test_tf = build_transforms("test", in_channels=in_channels, mean=mean, std=std)
    test_ds = BrainMRIDataset(
        manifest_path=manifest_path,
        split_path=split_path,
        split="test",
        fold=fold,
        dataset_filter=dataset_name,
        cache_dir=cfg["paths"]["cache_224"],
        image_size=int(cfg["preprocessing"]["image_size"]),
        percentile=float(cfg["preprocessing"]["figshare_percentile"]),
        transform=test_tf,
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

    # Save per-sample test predictions CSV
    pred_dir = ensure_dir(out_root / "predictions")
    pred_path = pred_dir / f"{run_id}.csv"
    pred_df = pd.DataFrame(
        {
            "image_id": test_ids,
            "true": y_test.tolist(),
            "pred": test_probs.argmax(axis=1).tolist(),
        }
    )
    for idx, cname in enumerate(class_names):
        pred_df[f"prob_{cname}"] = test_probs[:, idx]
    pending_predictions = pred_path.with_suffix(".csv.tmp")
    pred_df.to_csv(pending_predictions, index=False)
    pending_predictions.replace(pred_path)

    # Save full run metrics JSON
    metrics_dir = ensure_dir(out_root / "metrics")
    metrics_path = metrics_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "dataset": dataset_name,
        "model": "custom_cnn" if mcfg["name"] == "cnn" else mcfg["name"],
        "max_epochs": max_epochs,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "split_file": str(split_path.name),
        "split_sha256": split_sha256,
        "split_tag": split_tag,
        "fold": int(fold),
        "seed": int(seed),
        "device": str(device),
        "environment": get_env_metadata(),
        "training_compute": {
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "epochs_completed": len(history),
            "elapsed_train_validation_seconds": (
                sum(item["train_validation_seconds"] for item in history)
                if all("train_validation_seconds" in item for item in history) else None
            ),
        },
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
        "predictions_sha256": sha256_file(pred_path),
    }
    pending_metrics = metrics_path.with_suffix(".json.tmp")
    write_json(payload, pending_metrics)
    pending_metrics.replace(metrics_path)
    print(
        f"[{run_id}] Test acc={test_metrics['accuracy']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f} bal_acc={test_metrics['balanced_accuracy']:.4f} "
        f"ECE={test_metrics['ece_15']:.4f} -> {metrics_path}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a BrainScan AI classifier.")
    parser.add_argument("--config", default="configs/cnn.yaml")
    parser.add_argument("--dataset", choices=["figshare", "kaggle"], required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None, help="Optional max_epochs override.")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-training", action="store_true", help="Save and restore training at epoch boundaries.")
    parser.add_argument("--overfit-test", type=int, default=0, help="If >0, run N-image overfit sanity check.")
    args = parser.parse_args()

    if args.overfit_test > 0:
        cfg = load_config(args.config)
        if cfg["model"]["name"] != "cnn":
            parser.error("--overfit-test is available for the custom CNN only")
        res = run_overfit_check(
            cfg=cfg,
            dataset_name=args.dataset,
            split_file=args.split_file,
            fold=args.fold,
            seed=args.seed,
            n_samples=args.overfit_test,
            device=select_device(args.device),
        )
        print("Overfit test summary:", res)
    else:
        train_and_evaluate(
            config_path=args.config,
            dataset_name=args.dataset,
            split_file=args.split_file,
            fold=args.fold,
            seed=args.seed,
            max_epochs_override=args.epochs,
            out_dir=args.out_dir,
            checkpoint_dir=args.checkpoint_dir,
            device_arg=args.device,
            resume_training=args.resume_training,
        )


if __name__ == "__main__":
    main()
