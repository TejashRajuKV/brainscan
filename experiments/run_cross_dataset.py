"""Score a frozen Figshare or Kaggle model on the other dataset after overlap filtering."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset

from experiments.run_calibration import collect_logits
from src.data.preprocessing import resize_224
from src.data.splitting import figshare_review_groups
from src.evaluation.compare import add_intervals, group_intervals
from src.evaluation.study import MANIFESTS, STUDY_SPLITS, frozen_split, load_study_checkpoint, study_manifest
from src.training.train_cnn import select_device
from src.utils.io import ensure_dir, sha256_file, write_json


def hash_matches(source: pd.Series, candidates: pd.Series, threshold: int = 4) -> np.ndarray:
    reference = np.array([int(value, 16) for value in source], dtype=np.uint64)
    query = np.array([int(value, 16) for value in candidates], dtype=np.uint64)
    lookup = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)
    matches = []
    for start in range(0, len(query), 128):
        xor = query[start:start + 128, None] ^ reference[None, :]
        distances = lookup[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=-1)
        matches.extend((distances <= threshold).any(axis=1))
    return np.asarray(matches, dtype=bool)


def external_cohort(source_name, inventories, audit, classes, exposed_ids=None, slice_filter=False):
    target_name = "kaggle" if source_name == "figshare" else "figshare"
    for dataset, images in inventories.items():
        if not set(audit[f"{dataset}_image_id"]) <= set(images.index):
            raise ValueError("Cross-dataset audit IDs are missing from the inventories.")
    source, target = inventories[source_name], inventories[target_name]
    if exposed_ids is not None:
        source = source.loc[list(exposed_ids)]
        audit = audit.loc[audit[f"{source_name}_image_id"].isin(exposed_ids)]
    if target_name == "figshare" and slice_filter:
        groups = target.index.to_series()
    elif target_name == "figshare":
        if target.patient_id.isna().any():
            raise ValueError("Figshare patient IDs are incomplete.")
        groups = figshare_review_groups(target.patient_id)
    else:
        groups = target.group_id
    if groups.isna().any():
        raise ValueError(f"{target_name} duplicate or patient groups are incomplete.")
    direct = hash_matches(source.phash, target.phash) | target.sha256.isin(source.sha256).to_numpy()
    linked = target.index.isin(audit[f"{target_name}_image_id"]) | direct
    excluded = groups.isin(groups.loc[linked])
    shared = target.label.isin(classes)
    clean = target.loc[shared & ~excluded]
    return target_name, clean, int(shared.sum()), int((shared & excluded).sum())


class ExternalImages(Dataset):
    def __init__(self, rows: pd.DataFrame, cache: Path, dataset: str, classes: list[str], size: int):
        self.ids = list(rows.index)
        self.labels = [classes.index(label) for label in rows.label]
        self.cache, self.size = cache / dataset, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        path = self.cache / f"{self.ids[index]}.npy"
        image = np.load(path, allow_pickle=False).astype(np.float32)
        if image.shape != (self.size, self.size):
            image = resize_224(image, self.size).copy()
        return torch.from_numpy(image).unsqueeze(0), self.labels[index], self.ids[index]


def add_cross_intervals(result: dict, predictions: pd.DataFrame, groups: pd.Series) -> None:
    classes = result["classes"]
    label_to_id = {label: index for index, label in enumerate(classes)}
    data = pd.DataFrame({
        "group": groups.reindex(predictions.index), "true": predictions.label.map(label_to_id),
        "pred": predictions.prediction.map(label_to_id),
    })
    if data.isna().any().any():
        raise ValueError("Cross-dataset bootstrap requires a group and known classes for every image.")
    draws = 1000
    result.update(n_duplicate_groups=int(data.group.nunique()), bootstrap_draws=draws)
    add_intervals(result, group_intervals(data, len(classes), draws, result["source_seed"]))


def run(checkpoint: Path, cache: Path, output: Path, device: torch.device, slice_filter: bool = False) -> dict:
    study = load_study_checkpoint(checkpoint, device, cache_dir=cache)
    state = study.metadata
    source = state["dataset"]
    if state["split_file"] != STUDY_SPLITS[source]:
        raise ValueError("Use a checkpoint trained on the dataset's frozen grouped study split.")
    audit_path = MANIFESTS / "overlap_kaggle_figshare.csv"
    inventories = {name: study_manifest(name) for name in STUDY_SPLITS}
    classes = [label for label in state["class_names"] if all(label in set(rows.label) for rows in inventories.values())]
    exposed_ids = None
    if source == "kaggle":
        splits = pd.read_csv(frozen_split(state["split_file"])[0])
        exposed_ids = splits.loc[splits.fold.eq(state["fold"]) & splits.split.isin(["train", "val"]), "image_id"]
    elif slice_filter:
        raise ValueError("Slice filtering applies to a Figshare target.")
    target_name, clean, before, excluded = external_cohort(
        source, inventories, pd.read_csv(audit_path), classes, exposed_ids, slice_filter,
    )
    if clean.empty:
        raise ValueError("Overlap filtering left no external test slices.")
    absent = [label for label in classes if label not in set(clean.label)]
    if source == "figshare" and absent:
        raise ValueError("Overlap filtering left an incomplete shared-class cohort.")
    target = ExternalImages(clean, cache, target_name, classes, study.test.image_size)
    logits, labels = collect_logits(study.model, target, study.normalize, device)
    source_classes = state["class_names"]
    probabilities = softmax(logits[:, [source_classes.index(label) for label in classes]], axis=1)
    pred = probabilities.argmax(axis=1)
    predictions = clean[["label", "orig_split", "width", "height"]].copy()
    predictions["prediction"] = np.asarray(classes)[pred]
    predictions["full_head_prediction"] = np.asarray(source_classes)[logits.argmax(axis=1)]
    predictions["correct"] = labels == pred
    predictions["geometry"] = np.where(clean.width == clean.height, "square", "non-square")
    for index, label in enumerate(classes):
        predictions[f"prob_{label}"] = probabilities[:, index]
    subgroups = predictions.groupby(["label", "geometry"]).correct.agg(["count", "mean"])
    report = classification_report(labels, pred, labels=list(range(len(classes))),
                                   target_names=classes, output_dict=True, zero_division=0)
    stem = f"cross_{source}_{state['config']['model']['name']}_s{state['seed']}_f{state['fold']}"
    if slice_filter:
        stem += "_slice_filtered"
    tables = ensure_dir(output / "tables")
    predictions.to_csv(tables / f"{stem}_predictions.csv")
    subgroups.rename(columns={"mean": "recall"}).to_csv(tables / f"{stem}_geometry.csv")
    result = {
        "checkpoint_sha256": sha256_file(checkpoint), "training_split_sha256": state["split_sha256"],
        "overlap_audit_sha256": sha256_file(audit_path), "manifest_sha256": sha256_file(MANIFESTS / "dataset_manifest.csv"),
        "training_dataset": source, "evaluation_dataset": target_name, "classes": classes,
        "source_fold": state["fold"], "source_seed": state["seed"], "shared_before_filter": before,
        "excluded_shared": excluded, "n_test": len(clean),
        "class_counts": clean.label.value_counts().to_dict(),
        "accuracy": float((labels == pred).mean()),
        "macro_f1": None if absent else report["macro avg"]["f1-score"],
        "classes_without_test_examples": absent,
        "overlap_reference": "source_train_and_validation" if exposed_ids is not None else "entire_source_inventory",
        "n_overlap_reference_images": len(exposed_ids) if exposed_ids is not None else len(inventories[source]),
        "full_head_accuracy": float((predictions.full_head_prediction == clean.label).mean()),
        "full_head_predictions_outside_shared_classes": int((~predictions.full_head_prediction.isin(classes)).sum()),
        "target_exclusion_unit": ("image" if slice_filter else "reviewed_patient")
        if target_name == "figshare" else "duplicate_group",
        "per_class": {label: report[label] for label in classes},
        "confusion_matrix": confusion_matrix(labels, pred, labels=list(range(len(classes)))).tolist(),
    }
    if source == "figshare":
        add_cross_intervals(result, predictions, clean.group_id)
    write_json(result, tables / f"{stem}.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--slice-filter", action="store_true", help="Run the reverse slice-only sensitivity analysis.")
    args = parser.parse_args()
    print(run(args.checkpoint, args.cache_dir, args.output, select_device(args.device), args.slice_filter))
