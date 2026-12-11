"""E06: measure label predictability from image metadata on the frozen Kaggle split."""

from pathlib import Path

import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.splitting import assert_no_group_overlap
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json, sha256_file, write_json

SPLIT_FILE = "splits_kaggle_grouped.csv"
SHAPE_FEATURES = ["width", "height", "aspect_ratio", "file_size"]
INTENSITY_FEATURES = ["pixel_mean", "pixel_std", "border_mean", "border_std"]
FEATURE_SETS = {
    "all_metadata": SHAPE_FEATURES + INTENSITY_FEATURES,
    "dimensions_and_file_size": SHAPE_FEATURES,
    "intensity_and_border": INTENSITY_FEATURES,
}


def load_partitions(manifests: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    split_path = manifests / SPLIT_FILE
    digest = sha256_file(split_path)
    if digest != read_json(manifests / "splits_hashes.json")[SPLIT_FILE]:
        raise ValueError(f"Frozen split checksum mismatch: {SPLIT_FILE}")
    split = pd.read_csv(split_path, usecols=["image_id", "split", "fold"])
    split = split.loc[split["fold"] == 0]
    manifest = pd.read_csv(
        manifests / "dataset_manifest.csv",
        usecols=["image_id", "dataset", "label", "group_id", "is_corrupt"],
    )
    kaggle = manifest.loc[(manifest["dataset"] == "kaggle") & ~manifest["is_corrupt"]]
    features = pd.read_csv(
        manifests / "image_stats.csv", usecols=["image_id", *FEATURE_SETS["all_metadata"]]
    )
    data = split.merge(kaggle, on="image_id", validate="one_to_one")
    data = data.merge(features, on="image_id", validate="one_to_one")
    if set(data["image_id"]) != set(kaggle["image_id"]) or len(data) != len(split):
        raise ValueError("The frozen split, inventory, and metadata do not cover the same Kaggle images.")
    if data["group_id"].isna().any() or data[FEATURE_SETS["all_metadata"]].isna().any().any():
        raise ValueError("The Kaggle inventory is missing group IDs or required metadata.")
    assert_no_group_overlap(data)
    return data.loc[data["split"] == "train"], data.loc[data["split"] == "test"], digest


def main() -> None:
    root = get_project_root()
    config = load_config("configs/base.yaml")
    manifests = resolve_path(config["paths"]["manifests_dir"], root)
    train, test, digest = load_partitions(manifests)
    y_train, y_test = train["label"], test["label"]
    classes = sorted(config["datasets"]["kaggle"]["classes"])
    if set(y_train) != set(classes) or set(y_test) != set(classes):
        raise ValueError("Train and test must each contain the configured Kaggle classes.")

    rows = []
    details = {}
    for name, columns in FEATURE_SETS.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
        model.fit(train[columns], y_train)
        predicted = model.predict(test[columns])
        probabilities = model.predict_proba(test[columns])
        rows.append(
            {
                "feature_set": name,
                "accuracy": accuracy_score(y_test, predicted),
                "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
                "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
                "macro_roc_auc_ovr": roc_auc_score(
                    y_test, probabilities, labels=classes, multi_class="ovr", average="macro"
                ),
            }
        )
        details[name] = {
            "features": columns,
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=classes).tolist(),
            "recall": dict(zip(classes, recall_score(y_test, predicted, labels=classes, average=None).tolist())),
        }

    tables = ensure_dir(resolve_path(config["paths"]["results_dir"], root) / "tables")
    results = pd.DataFrame(rows)
    results.to_csv(tables / "e06_metadata_baseline.csv", index=False, float_format="%.8f", lineterminator="\n")
    write_json(
        {
            "dataset": "kaggle",
            "split": SPLIT_FILE,
            "split_sha256": digest,
            "image_stats_sha256": sha256_file(manifests / "image_stats.csv"),
            "sklearn": sklearn.__version__,
            "fold": 0,
            "train_count": len(train),
            "test_count": len(test),
            "class_order": classes,
            "chance_balanced_accuracy": 1 / len(classes),
            "chance_roc_auc": 0.5,
            "feature_sets": details,
        },
        tables / "e06_metadata_details.json",
    )
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
