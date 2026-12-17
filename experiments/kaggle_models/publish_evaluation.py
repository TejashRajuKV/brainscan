"""Build Model Lab evidence from finished Kaggle checkpoints and optional external cases."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from math import ceil
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.utils.config import get_project_root, load_config
from src.utils.io import read_json, sha256_file, write_json

ROOT = get_project_root()
MANIFESTS = ROOT / "data/manifests"
SPLIT = MANIFESTS / "splits_kaggle_unique_clean.csv"
LABELS = ("glioma", "meningioma", "notumor", "pituitary")
KINDS = ("real_mri", "synthetic", "unsuitable")


def frozen_digest():
    digest = sha256_file(SPLIT)
    if digest != read_json(MANIFESTS / "splits_kaggle_clean_hashes.json")[SPLIT.name]:
        raise ValueError("The frozen Kaggle split checksum does not match")
    return digest


def classification(labels, probabilities, classes):
    predicted = probabilities.argmax(axis=1)
    ids = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=ids, zero_division=0,
    )
    return {
        "accuracy": float((labels == predicted).mean()),
        "macro_f1": float(f1.mean()),
        "confusion": confusion_matrix(labels, predicted, labels=ids).tolist(),
        "per_class": [
            {"label": name, "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(classes)
        ],
    }


def threshold_for_coverage(probs, coverage=0.90):
    scores = np.sort(probs.max(axis=1))[::-1]
    return float(scores[ceil(len(scores) * coverage) - 1])


def selective(labels, probs, threshold):
    accepted = probs.max(axis=1) >= threshold
    correct = probs.argmax(axis=1) == labels
    return {
        "total": len(labels), "answered": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
    }


def select_models(validation, labels, classes):
    """Choose the best single model and pair by validation macro-F1, breaking ties by name."""
    def score(probs):
        return f1_score(labels, probs.argmax(axis=1), labels=range(len(classes)), average="macro",
                        zero_division=0)
    baseline = min(validation, key=lambda name: (-score(validation[name]), name))
    pairs = list(combinations(sorted(validation), 2))
    pair = min(pairs, key=lambda names: (-score((validation[names[0]] + validation[names[1]]) / 2), names)) if pairs else None
    weakest = int(np.argmin([row["recall"] for row in
                            classification(labels, validation[baseline], classes)["per_class"]]))
    return baseline, pair, weakest


@dataclass(frozen=True)
class Run:
    path: Path
    receipt: dict
    checkpoint: Path


def load_run(path, checkpoint_dir, digest):
    receipt = read_json(path)
    if (receipt.get("smoke_test") or receipt["dataset"] != "kaggle" or receipt["split_file"] != SPLIT.name
            or receipt["fold"] != 0 or tuple(receipt["class_names"]) != LABELS):
        raise ValueError(f"Only complete runs on the current frozen Kaggle split are supported: {path}")
    if receipt.get("split_sha256", digest) != digest:
        raise ValueError(f"Split mismatch in {path}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", receipt["run_id"]):
        raise ValueError(f"Invalid run ID in {path}")
    checkpoint = checkpoint_dir / f"{receipt['run_id']}_best.pt"
    if receipt.get("checkpoint_sha256") and sha256_file(checkpoint) != receipt["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
    return Run(path, receipt, checkpoint)


def load_inference(checkpoint, digest, device, receipt=None):
    import torch
    from src.data.preprocessing import build_transforms
    from src.models.kaggle_models import build_kaggle_model

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("split_sha256", digest) != digest or state.get("fold", 0) != 0:
        raise ValueError(f"Checkpoint split mismatch: {checkpoint}")
    if tuple(state["class_names"]) != LABELS:
        raise ValueError(f"Unexpected checkpoint classes: {checkpoint}")
    config = state["config"]["model"]
    if receipt and (state["model_name"] != receipt["model"] or state["best_epoch"] != receipt["best_epoch"]
                    or state["config"] != receipt["config"] or state.get("seed", receipt["seed"]) != receipt["seed"]):
        raise ValueError(f"Checkpoint does not match its training receipt: {checkpoint}")
    channels = config["in_channels"]
    model = build_kaggle_model(state["model_name"], num_classes=len(LABELS), in_channels=channels,
                               pretrained=False, variant=str(config.get("variant", "tiny")),
                               dropout=float(config.get("dropout", 0.2)))
    model.load_state_dict(state["state_dict"])
    transform = build_transforms("test", channels, state["norm_mean"], state["norm_std"],
                                 margin_crop=state.get("margin_crop", 0.0))
    return model.to(device).eval(), transform, state


def infer_split(checkpoint, partition, digest, device, cache, receipt=None):
    import torch
    from src.data.dataset import BrainMRIDataset

    model, transform, state = load_inference(checkpoint, digest, device, receipt)
    dataset = BrainMRIDataset(MANIFESTS / "dataset_manifest.csv", SPLIT, partition,
                              cache_dir=cache or state["config"]["paths"]["cache_224"], transform=transform)
    with torch.inference_mode():
        probabilities = np.concatenate([
            model(images.to(device)).softmax(dim=1).cpu().numpy()
            for images, _, _ in torch.utils.data.DataLoader(dataset, batch_size=16)
        ])
    return pd.DataFrame(probabilities, index=dataset.image_ids, columns=LABELS), np.asarray(dataset.label_ids)


def explorer(run, labels, scores, output, threshold, overlay_writer=None):
    metrics = classification(labels, scores.to_numpy(), LABELS)
    examples = []
    predicted = scores.to_numpy().argmax(axis=1)
    confidence = scores.max(axis=1).to_numpy()
    overlays = {(row["image_id"], row["true_label"], row["pred_label"]): row
                for row in run.receipt.get("medcam_overlays", [])}
    for true_id in range(len(LABELS)):
        for pred_id in range(len(LABELS)):
            matches = np.flatnonzero((labels == true_id) & (predicted == pred_id))
            for i in sorted(matches, key=lambda i: (
                (scores.index[i], LABELS[true_id], LABELS[pred_id]) not in overlays, -confidence[i]
            ))[:5]:
                image_id = scores.index[i]
                case = {"id": image_id, "true": LABELS[true_id], "predicted": LABELS[pred_id],
                        "confidence": float(confidence[i]), "unsure": bool(confidence[i] < threshold)}
                overlay = overlays.get((image_id, case["true"], case["predicted"]))
                if overlay:
                    filename = Path(overlay["overlay_path"]).name
                    source = run.path.parent.parent / "figures/medcam" / run.receipt["run_id"] / filename
                    if source.is_file() and source.suffix.lower() == ".png":
                        target = output / "overlays" / run.receipt["run_id"] / filename
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, target)
                        case["overlay"] = target.relative_to(output).as_posix()
                if overlay_writer and i == matches[np.argmax(confidence[matches])] and not case.get("overlay"):
                    case["overlay"] = overlay_writer(i, case)
                examples.append(case)
    return {**metrics, "examples": examples}


def make_overlay_writer(run, digest, device, cache, output):
    from src.data.dataset import BrainMRIDataset
    from src.explainability.medcam_xai import generate_medcam_map, save_medcam_overlay

    model, transform, state = load_inference(run.checkpoint, digest, device, run.receipt)
    dataset = BrainMRIDataset(MANIFESTS / "dataset_manifest.csv", SPLIT, "test",
                              cache_dir=cache or state["config"]["paths"]["cache_224"], transform=transform)

    def save(index, case):
        tensor, _, image_id = dataset[index]
        if image_id != case["id"]:
            raise ValueError("MedCAM image does not match the evaluation case")
        result = generate_medcam_map(model, run.receipt["model"], tensor,
                                     target_class=LABELS.index(case["predicted"]))
        target = output / "overlays" / run.receipt["run_id"] / f"{image_id}_gcam.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        save_medcam_overlay(dataset._load_224_array(index), result["heatmap"], target,
                            pred_label=case["predicted"], true_label=case["true"],
                            confidence=case["confidence"])
        return target.relative_to(output).as_posix()

    return save


def challenge_cases(path):
    """Audit sourced real cases against all Kaggle images and each other."""
    from PIL import Image
    from src.data.inventory import compute_image_hashes_and_stats

    records = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "kind", "path", "source", "label", "label_evidence"}
    if not required.issubset(records) or records.empty or records.id.eq("").any() or records.id.duplicated().any():
        raise ValueError("Provide unique case IDs and all external manifest columns")
    audit = load_config(ROOT / "configs/audit.yaml")["audit"]
    distance = audit["primary_phash_threshold"]
    hashes = pd.read_csv(MANIFESTS / "dataset_manifest.csv").query("dataset == 'kaggle' and not is_corrupt")
    details = pd.read_csv(MANIFESTS / "inventory_details.csv").set_index("image_id")
    hashes = hashes.join(details[["decoded_sha256"]], on="image_id")
    if hashes[["sha256", "decoded_sha256", "phash"]].isna().any().any():
        raise ValueError("Kaggle hash inventory is incomplete")
    files, decoded = set(hashes.sha256), set(hashes.decoded_sha256)
    upright = {int(code, 16) for code in hashes.phash}
    prior = set()
    cases = []
    for row in records.to_dict("records"):
        kind, label = row["kind"], row["label"]
        if (kind not in KINDS or not row["source"].strip() or not row["path"].strip()
                or (kind == "real_mri" and (label not in LABELS or not row["label_evidence"].strip()))
                or (kind != "real_mri" and label)):
            raise ValueError(f"Invalid cohort, source, or label evidence for {row['id']}")
        image_path = path.parent / row["path"]
        with Image.open(image_path) as img:
            metrics = compute_image_hashes_and_stats(img.convert("L"), audit["hash_resize"])
        digest = sha256_file(image_path)
        variants = [int(metrics[key], 16) for key in ("phash", "phash_hflip", "phash_vflip", "phash_rot180")]
        match = digest in files or metrics["decoded_sha256"] in decoded or any(
            (variant ^ ref).bit_count() <= distance for variant in variants for ref in upright
        )
        duplicate = any((variant ^ ref).bit_count() <= distance for variant in variants for ref in prior)
        if kind == "real_mri" and not match and not duplicate:
            prior.add(variants[0])
        cases.append(({key: row[key] for key in ("id", "kind", "label", "source", "label_evidence")},
                      image_path, "Kaggle match" if match else "External duplicate" if duplicate else None))
    return cases


def external_results(cases, model, transform, device, threshold, size):
    import torch
    from src.data.preprocessing import load_grayscale_01, resize_224

    rows, labels, real_probs = [], [], []
    for case, path, exclusion in cases:
        result = {**case, "exclusion": exclusion}
        if not exclusion:
            image = resize_224(load_grayscale_01(path), image_size=size)
            with torch.inference_mode():
                probs = model(transform(torch.from_numpy(image)[None]).unsqueeze(0).to(device)).softmax(1)[0].cpu().numpy()
            pred = int(probs.argmax())
            result.update(predicted=LABELS[pred], confidence=float(probs[pred]), unsure=bool(probs[pred] < threshold))
            if case["kind"] == "real_mri":
                labels.append(LABELS.index(case["label"]))
                real_probs.append(probs)
        rows.append(result)
    return {"cases": rows, "real": selective(np.asarray(labels), np.stack(real_probs), threshold) if labels else None}


def publish(receipts, checkpoints, output, cache=None, external=None, device="cpu", generate_overlays=False):
    from src.training.train_cnn import select_device

    device = select_device(device)
    digest = frozen_digest()
    runs = [load_run(path, checkpoints, digest) for path in receipts]
    if len({run.receipt["model"] for run in runs}) != len(runs) or len({run.receipt["seed"] for run in runs}) != 1:
        raise ValueError("Supply one completed run per model from the same seed")
    validation, validation_ids = {}, None
    for run in runs:
        val, labels = infer_split(run.checkpoint, "val", digest, device, cache, run.receipt)
        if validation_ids is not None and not val.index.equals(validation_ids):
            raise ValueError("Validation image order does not match")
        validation_ids = val.index
        validation[run.receipt["model"]] = val.to_numpy()
    baseline, pair, weakest = select_models(validation, labels, LABELS)
    thresholds = {name: threshold_for_coverage(scores) for name, scores in validation.items()}
    checkpoint_hashes = {run.receipt["model"]: sha256_file(run.checkpoint) for run in runs}
    selection = {"baseline": baseline, "pair": pair, "weakest_class": LABELS[weakest],
                 "coverage_target": 0.9, "thresholds": thresholds, "split_sha256": digest,
                 "checkpoint_sha256": checkpoint_hashes}
    write_json(selection, output / "validation_selection.json")
    cases = challenge_cases(external) if external else None
    test_scores, test_ids, reports = {}, None, {}
    for run in runs:
        name = run.receipt["model"]
        test, test_labels = infer_split(run.checkpoint, "test", digest, device, cache, run.receipt)
        if test_ids is not None and not test.index.equals(test_ids):
            raise ValueError("Test image order does not match")
        test_ids = test.index
        test_scores[name] = test.to_numpy()
        overlay_writer = make_overlay_writer(run, digest, device, cache, output) if generate_overlays else None
        reports[name] = {**explorer(run, test_labels, test, output, thresholds[name], overlay_writer),
                         "threshold": thresholds[name],
                         "selective": selective(test_labels, test.to_numpy(), thresholds[name])}
    ensemble = None
    if pair:
        combined = classification(test_labels, (test_scores[pair[0]] + test_scores[pair[1]]) / 2, LABELS)
        ensemble = {"pair": pair, "baseline": baseline, "weakest_class": LABELS[weakest],
                    "baseline_macro_f1": reports[baseline]["macro_f1"], "macro_f1": combined["macro_f1"],
                    "baseline_recall": reports[baseline]["per_class"][weakest]["recall"],
                    "recall": combined["per_class"][weakest]["recall"]}
    outside = None
    if cases:
        checkpoint = next(run.checkpoint for run in runs if run.receipt["model"] == baseline)
        model, transform, state = load_inference(checkpoint, digest, device)
        outside = {"model": baseline, **external_results(cases, model, transform, device, thresholds[baseline],
                   state["config"]["preprocessing"]["image_size"])}
    temporary = output / "evaluation.tmp"
    write_json({"labels": LABELS, "models": reports, "ensemble": ensemble, "external": outside,
                "split_sha256": digest}, temporary)
    temporary.replace(output / "evaluation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+", help="Completed Kaggle run metrics JSON files")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--external-manifest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--generate-overlays", action="store_true",
                        help="Generate a MedCAM overlay for one representative sample per populated matrix cell")
    parser.add_argument("--output", type=Path, default=ROOT / "frontend/public/evaluation")
    args = parser.parse_args()
    publish(args.receipts, args.checkpoints, args.output, args.cache_dir, args.external_manifest, args.device, args.generate_overlays)


if __name__ == "__main__":
    main()
