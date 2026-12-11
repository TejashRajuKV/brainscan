"""E09: fit temperature and a reject threshold on validation, then evaluate frozen test data."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from torch.utils.data import DataLoader

from src.data.dataset import BrainMRIDataset
from src.evaluation.study import MANIFESTS, frozen_split, load_study_checkpoint
from src.reliability.image_screen import ImageScreen
from src.training.train_cnn import compute_brier, compute_ece, select_device
from src.utils.io import ensure_dir, read_json, sha256_file, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    def negative_log_likelihood(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float((logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]).mean())

    result = minimize_scalar(negative_log_likelihood, bounds=(-4, 4), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed.")
    return float(np.exp(result.x))


def validation_threshold(confidence: np.ndarray, coverage: float) -> float:
    kept = int(np.ceil(len(confidence) * coverage))
    return float(np.sort(confidence)[-kept])


@torch.inference_mode()
def collect_logits(model, dataset, normalize, device) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = [], []
    for images, targets, _ in DataLoader(dataset, batch_size=32):
        model_input = torch.stack([normalize(image) for image in images]).to(device)
        logits.append(model(model_input).float().cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(logits).astype(np.float64), np.concatenate(labels)


def run(
    checkpoint: Path, output: Path, device: torch.device, cache_dir: Path | None = None,
    image_screen: Path | None = None,
) -> dict:
    study = load_study_checkpoint(checkpoint, device, cache_dir=cache_dir)
    metadata = study.metadata
    split, digest = frozen_split(metadata["split_file"])
    model_id = metadata["config"]["model"]["name"]
    dataset = metadata["dataset"]
    val = BrainMRIDataset(
        MANIFESTS / "dataset_manifest.csv", split, "val", fold=metadata["fold"],
        dataset_filter=dataset, cache_dir=study.test.cache_dir,
        image_size=study.test.image_size, percentile=study.test.percentile,
    )
    val_logits, val_labels = collect_logits(study.model, val, study.normalize, device)
    temperature = fit_temperature(val_logits, val_labels)
    coverage = 0.90
    threshold = validation_threshold(softmax(val_logits / temperature, axis=1).max(axis=1), coverage)
    test_logits, test_labels = collect_logits(study.model, study.test, study.normalize, device)
    before = softmax(test_logits, axis=1)
    after = softmax(test_logits / temperature, axis=1)
    confidence = after.max(axis=1)
    correct = after.argmax(axis=1) == test_labels
    accepted = confidence >= threshold
    run_id = f"{dataset}_{model_id}_{split.stem.removeprefix(f'splits_{dataset}_')}_s{metadata['seed']}_f{metadata['fold']}"
    result = {
        "run_id": run_id, "dataset": dataset, "model": model_id,
        "fold": metadata["fold"], "seed": metadata["seed"],
        "split_sha256": digest, "checkpoint_sha256": sha256_file(checkpoint),
        "temperature": temperature, "threshold": threshold, "validation_target_coverage": coverage,
        "n_val": len(val), "n_test": len(study.test),
        "ece_before": compute_ece(before, test_labels), "ece_after": compute_ece(after, test_labels),
        "brier_before": compute_brier(before, test_labels, before.shape[1]),
        "brier_after": compute_brier(after, test_labels, after.shape[1]),
        "test_coverage": float(accepted.mean()),
        "test_accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
    }
    if image_screen is not None:
        record = read_json(image_screen)
        if record["dataset"] != dataset or record["split_sha256"] != digest or record["fold"] != metadata["fold"]:
            raise ValueError("The image screen must use the same frozen split and fold as the checkpoint.")
        screen = ImageScreen.from_record(record)
        passed = np.array([not screen.rejects(image[0].numpy()) for image, _, _ in study.test])
        combined = accepted & passed
        result["image_screen"] = {
            "parameters_sha256": sha256_file(image_screen),
            "test_coverage": float(combined.mean()),
            "test_accepted_accuracy": float(correct[combined].mean()) if combined.any() else None,
            "test_screen_rejected": int((~passed).sum()),
        }
    tables = ensure_dir(output / "tables")
    result_path = tables / f"e09_{run_id}.json"
    pending_result = result_path.with_suffix(".tmp")
    write_json(result, pending_result)
    pending_result.replace(result_path)
    # Only the validation-derived parameters are needed by the demo.
    write_json(
        {key: result[key] for key in ("checkpoint_sha256", "temperature", "threshold")},
        checkpoint.with_suffix(".calibration.json"),
    )
    order = np.argsort(-confidence, kind="stable")
    # Include all ties at a confidence threshold.
    cutoffs = np.r_[np.flatnonzero(np.diff(confidence[order])), len(order) - 1] + 1
    curve = pd.DataFrame({
        "coverage": cutoffs / len(order),
        "risk": 1 - np.cumsum(correct[order])[cutoffs - 1] / cutoffs,
    })
    if image_screen is not None:
        screened_order = order[passed[order]]
        if len(screened_order):
            screened_cutoffs = np.r_[np.flatnonzero(np.diff(confidence[screened_order])), len(screened_order) - 1] + 1
            screened_curve = pd.DataFrame({
                "coverage": screened_cutoffs / len(test_labels),
                "risk": 1 - np.cumsum(correct[screened_order])[screened_cutoffs - 1] / screened_cutoffs,
            })
            screened_curve.to_csv(tables / f"e09_screened_risk_coverage_{run_id}.csv", index=False)
    curve.to_csv(tables / f"e09_risk_coverage_{run_id}.csv", index=False)
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.plot(curve.coverage, curve.risk)
    if accepted.any():
        axis.scatter(accepted.mean(), 1 - correct[accepted].mean(), label="Validation threshold", zorder=2)
        axis.legend()
    axis.set(xlabel="Coverage", ylabel="Error among accepted predictions", title=f"E09 risk–coverage · {dataset} {model_id}")
    axis.set_xlim(0, 1)
    figure.savefig(ensure_dir(output / "figures") / f"e09_risk_coverage_{run_id}.png", dpi=150)
    plt.close(figure)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-dir", type=Path, help="Override the local cache path saved in the checkpoint.")
    parser.add_argument("--image-screen", type=Path, help="Evaluate the installed screen and confidence rule together.")
    args = parser.parse_args()
    print(run(args.checkpoint, args.output, select_device(args.device), args.cache_dir, args.image_screen))


if __name__ == "__main__":
    main()
