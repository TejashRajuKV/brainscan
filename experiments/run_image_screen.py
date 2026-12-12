"""Fit an MRI image screen and test it on held-out slices and local non-MRI controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from skimage import data

from src.data.dataset import BrainMRIDataset
from src.data.kaggle_linked import NAME as LINKED_SPLIT, validate_linked_split
from src.data.preprocessing import load_grayscale_01, resize_224
from src.evaluation.study import MANIFESTS, STUDY_SPLITS, frozen_split
from src.reliability.image_screen import ImageScreen, image_features
from src.utils.io import ensure_dir, sha256_file, write_json

CONTROLS = (
    "astronaut.png", "brick.png", "camera.png", "cell.png", "chelsea.png",
    "chessboard_GRAY.png", "clock_motion.png", "coffee.png", "coins.png", "grass.png",
    "gravel.png", "horse.png", "ihc.png", "microaneurysms.png", "moon.png",
    "motorcycle_left.png", "page.png", "phantom.png", "retina.jpg", "rocket.jpg",
)


def run(dataset: str, cache: Path, checkpoint_dir: Path, output: Path, *, linked: bool = False) -> dict:
    if linked and dataset != "kaggle":
        raise ValueError("The linked split is available only for Kaggle")
    split, digest = frozen_split(LINKED_SPLIT if linked else STUDY_SPLITS[dataset])
    if linked:
        validate_linked_split(MANIFESTS, split)
    partitions = {}
    for name in ("train", "val", "test"):
        images = BrainMRIDataset(MANIFESTS / "dataset_manifest.csv", split, name, fold=0,
                                 dataset_filter=dataset, cache_dir=cache)
        partitions[name] = np.stack([image_features(image[0].numpy()) for image, _, _ in images])
    estimator = LedoitWolf().fit(partitions["train"])
    screen = ImageScreen(estimator.location_, estimator.precision_, 1.0)
    threshold = float(np.quantile(screen.distances(partitions["val"]), 0.95, method="higher"))
    record = {
        "dataset": dataset, "split_sha256": digest, "fold": 0,
        "center": estimator.location_.tolist(), "precision": estimator.precision_.tolist(),
        "threshold": threshold,
    }
    control_dir = Path(data.__file__).parent
    controls = [control_dir / name for name in CONTROLS]
    features = np.stack([image_features(resize_224(load_grayscale_01(path, dataset))) for path in controls])
    negative_scores = screen.distances(features)
    positive_scores = screen.distances(partitions["test"])
    result = {
        "dataset": dataset, "split_sha256": digest, "fold": 0, "threshold": threshold,
        "n_train": len(partitions["train"]), "n_validation": len(partitions["val"]),
        "n_test_mri": len(positive_scores), "test_mri_rejected": int((positive_scores > threshold).sum()),
        "n_non_mri_controls": len(controls), "non_mri_rejected": int((negative_scores > threshold).sum()),
        "control_auroc": float(roc_auc_score(
            np.r_[np.zeros(len(positive_scores)), np.ones(len(negative_scores))],
            np.r_[positive_scores, negative_scores],
        )),
        "controls": "Bundled scikit-image images; proxy sources, no clinical or external MRI validation.",
    }
    tables = ensure_dir(output / "tables")
    write_json(result, tables / f"image_screen_{dataset}.json")
    write_json(record, tables / f"image_screen_{dataset}_parameters.json")
    pd.DataFrame({
        "image": CONTROLS, "sha256": [sha256_file(path) for path in controls],
        "distance": negative_scores, "rejected": negative_scores > threshold,
    }).to_csv(tables / f"image_screen_{dataset}_controls.csv", index=False)
    write_json(record, ensure_dir(checkpoint_dir) / f"{dataset}.image-screen.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(STUDY_SPLITS))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/demo"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--linked", action="store_true", help="Use the stricter Kaggle split.")
    args = parser.parse_args()
    print(run(args.dataset, args.cache_dir, args.checkpoint_dir, args.output, linked=args.linked))
