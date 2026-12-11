"""Report known compute provenance for training receipts, with missing times left blank."""

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import read_json, sha256_file


def summarize(directories: list[Path], benchmark: Path) -> pd.DataFrame:
    reference = pd.read_csv(benchmark).set_index(["dataset", "model", "fold", "seed"])
    rows = []
    fingerprints = set()
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            digest = sha256_file(path)
            if digest in fingerprints:
                continue
            fingerprints.add(digest)
            receipt = read_json(path)
            if not {"history", "run_id", "test_metrics", "model"} <= receipt.keys():
                continue
            key = (receipt["dataset"], receipt["model"], receipt["fold"], receipt["seed"])
            compute = receipt.get("training_compute", {})
            score = receipt["test_metrics"]
            matches = key in reference.index and all(
                abs(reference.at[key, metric] - score[metric]) < 1e-10
                for metric in ("accuracy", "macro_f1")
            )
            rows.append({
                "run_id": receipt["run_id"], "dataset": key[0], "model": key[1], "fold": key[2], "seed": key[3],
                "split_tag": receipt.get("split_tag"), "device": receipt.get("device"),
                "hardware": compute.get("hardware"), "max_epochs": receipt.get("max_epochs"),
                "epochs_completed": len(receipt["history"]), "best_epoch": receipt["best_epoch"],
                "train_validation_seconds": compute.get("elapsed_train_validation_seconds"),
                "matches_published_benchmark_scores": bool(matches), "receipt_sha256": digest,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--benchmark", type=Path, default=Path("results/tables/transfer_per_run.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/tables/review_training_compute.csv"))
    args = parser.parse_args()
    table = summarize(args.metrics, args.benchmark)
    if table.empty:
        parser.error("No completed training receipts with epoch history were found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Reported {len(table)} receipts. {table.train_validation_seconds.notna().sum()} have measured training time.")
