"""Restore and verify Anil's original grouped benchmark archive."""

import argparse
import csv
import json
import math
from pathlib import Path
from shutil import copy2, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.utils.io import sha256_file


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data/manifests"
TABLES = ROOT / "results/tables"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_archive(archive, destination):
    with ZipFile(archive) as bundle:
        seen = set()
        for member in bundle.infolist():
            if member.is_dir():
                continue
            parts = member.filename.split("/")
            if (parts[0] not in {"checkpoints", "results"}
                    or any(part in {"", ".", ".."} or ":" in part or "\\" in part for part in parts)
                    or member.filename.casefold() in seen):
                raise ValueError(f"Unexpected archive entry: {member.filename}")
            seen.add(member.filename.casefold())
            path = destination.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, path.open("xb") as target:
                copyfileobj(source, target)


def verify_archive(directory):
    frozen = read_json(MANIFESTS / "splits_hashes.json")
    labels = {row["image_id"]: row["label_id"] for row in read_rows(MANIFESTS / "dataset_manifest.csv")}
    tests = {}
    for dataset, regime in (("figshare", "patient_reviewed"), ("kaggle", "grouped")):
        split = f"splits_{dataset}_{regime}.csv"
        path = MANIFESTS / split
        if sha256_file(path) != frozen[split]:
            raise ValueError(f"Frozen split checksum mismatch: {split}")
        for row in read_rows(path):
            if row["split"] == "test":
                tests.setdefault((split, row["fold"]), set()).add(row["image_id"])

    inventory = []
    published = read_rows(TABLES / "transfer_per_run.csv")
    for row in published:
        dataset, model, fold, seed = (row[key] for key in ("dataset", "model", "fold", "seed"))
        regime = "patient_reviewed" if dataset == "figshare" else "grouped"
        split = f"splits_{dataset}_{regime}.csv"
        tag = "cnn" if model == "custom_cnn" else model
        run = f"{dataset}_{tag}_{regime}_s{seed}_f{fold}"
        receipt = directory / "results/metrics" / f"{run}.json"
        prediction = directory / "results/predictions" / f"{run}.csv"
        checkpoint = directory / "checkpoints" / f"{run}_best.pt"
        explanation = directory / "results/explainability" / checkpoint.stem
        metrics = read_json(receipt)
        if (metrics["run_id"] != run or not metrics["history"]
                or Path(metrics["split_file"]).name != split or metrics["split_sha256"] != frozen[split]):
            raise ValueError(f"Run receipt mismatch: {run}")
        for file, key in ((prediction, "predictions_sha256"), (checkpoint, "checkpoint_sha256")):
            if sha256_file(file) != metrics[key]:
                raise ValueError(f"Checksum mismatch: {file}")
        predictions = read_rows(prediction)
        ids = {item["image_id"] for item in predictions}
        if (len(ids) != len(predictions) or ids != tests[split, fold]
                or any(item["true"] != labels[item["image_id"]] for item in predictions)):
            raise ValueError(f"Held-out images or labels mismatch: {run}")
        for key in ("accuracy", "macro_f1"):
            if not math.isclose(metrics["test_metrics"][key], float(row[key]), rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Published {key} mismatch: {run}")
        explain = read_json(explanation / "run.json")
        if any(explain[key] != metrics[key] for key in ("checkpoint_sha256", "split_sha256", "dataset", "seed", "fold")):
            raise ValueError(f"Explainability provenance mismatch: {run}")
        inventory.append({
            "run_id": run, "dataset": dataset, "model": model, "fold": fold, "seed": seed,
            "epochs_recorded": len(metrics["history"]), "heldout_images": len(predictions),
            "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
            "split_sha256": frozen[split], "metrics_sha256": sha256_file(receipt),
            "predictions_sha256": metrics["predictions_sha256"], "checkpoint_sha256": metrics["checkpoint_sha256"],
            "explainability_figures": len(list(explanation.glob("*.png"))),
        })
    if len({row["run_id"] for row in inventory}) != 54 or len(inventory) != 54:
        raise ValueError("Expected 54 unique grouped benchmark runs.")
    return inventory


def restore(archive, cnn_results, destination):
    if destination.exists():
        return verify_archive(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "archive"
        extract_archive(archive, staged)
        for folder, suffix in (("metrics", ".json"), ("predictions", ".csv")):
            for source in (cnn_results / folder).glob(f"*_cnn_*{suffix}"):
                target = staged / "results" / folder / source.name
                if not target.exists():
                    copy2(source, target)
        inventory = verify_archive(staged)
        staged.rename(destination)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "BrainScan_Grouped_Benchmarks_and_Explainability.zip")
    parser.add_argument("--cnn-results", type=Path, default=ROOT / "BrainScan_Anil_18_Grouped_Custom_CNN_Runs (1)/results")
    parser.add_argument("--destination", type=Path, default=ROOT / "data/raw/anil-grouped-benchmark")
    args = parser.parse_args()
    inventory = restore(args.archive, args.cnn_results, args.destination)
    with (TABLES / "grouped_benchmark_archive.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(inventory)
    print(f"Verified {len(inventory)} runs in {args.destination}.")


if __name__ == "__main__":
    main()
