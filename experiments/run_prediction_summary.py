"""Compare held-out slice and patient scores and score matched three-model ensembles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data.splitting import figshare_review_groups
from src.evaluation.compare import load_predictions
from src.evaluation.probabilities import mean_probabilities
from src.evaluation.study import SEEDS, STUDY_SPLITS, frozen_split, study_manifest
from src.utils.config import load_config
from src.utils.io import ensure_dir, read_json

MEMBERS = ("cnn", "resnet18", "mobilenetv2")


def score(labels, predictions, classes):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=range(len(classes)), average="macro", zero_division=0),
    }


def patient_scores(predictions, columns, classes):
    grouped = predictions.groupby("group", dropna=False)
    if predictions.group.isna().any() or not grouped.true.nunique().eq(1).all():
        raise ValueError("Every patient needs one consistent ground-truth class.")
    means = grouped[columns].mean().to_numpy()
    patients = grouped.true.first()
    return {"n_patients": len(patients), **score(patients, means.argmax(axis=1), classes)}


def run(sources: list[Path], output: Path, cohort: str) -> tuple[list, list]:
    datasets = load_config("configs/base.yaml")["datasets"]
    patient_rows, ensemble_rows = [], []
    for dataset, split_name in STUDY_SPLITS.items():
        split_path, digest = frozen_split(split_name)
        splits = pd.read_csv(split_path).query("split == 'test'")
        manifest = study_manifest(dataset)
        manifest["group"] = figshare_review_groups(manifest.patient_id) if dataset == "figshare" else manifest.group_id
        classes = datasets[dataset]["classes"]
        columns = [f"prob_{label}" for label in classes]
        tag = "patient_reviewed" if dataset == "figshare" else "grouped"
        for fold, partition in splits.groupby("fold"):
            test = manifest.loc[partition.image_id]
            for seed in SEEDS:
                available, hashes = {}, {}
                for model in MEMBERS:
                    run_id = f"{dataset}_{model}_{tag}_s{seed}_f{fold}"
                    paths = [(source / "metrics" / f"{run_id}.json", source / "predictions" / f"{run_id}.csv")
                             for source in sources]
                    found = [(meta, preds) for meta, preds in paths if meta.is_file() and preds.is_file()]
                    if not found:
                        continue
                    if len(found) != 1:
                        raise ValueError(f"Multiple receipts for {run_id}. Choose one source.")
                    metrics_path, predictions_path = found[0]
                    receipt = read_json(metrics_path)
                    expected = (run_id, digest, dataset, fold, seed, classes)
                    actual = tuple(receipt[key] for key in (
                        "run_id", "split_sha256", "dataset", "fold", "seed", "class_names",
                    ))
                    if actual != expected:
                        raise ValueError(f"Unexpected training or class provenance: {metrics_path}")
                    if cohort == "benchmark" and receipt["max_epochs"] != receipt["config"]["training"]["max_epochs"]:
                        raise ValueError(f"Reduced training budget belongs in the pilot cohort: {metrics_path}")
                    table = load_predictions(predictions_path, receipt, test)
                    mean_probabilities([table[columns].to_numpy()])
                    available[model] = table
                    hashes[model] = receipt["predictions_sha256"]
                common = dict(cohort=cohort, dataset=dataset, fold=fold, seed=seed,
                              split_sha256=digest, n_slices=len(test))
                if len(available) == len(MEMBERS):
                    average = mean_probabilities([available[model][columns].to_numpy() for model in MEMBERS])
                    ensemble = available[MEMBERS[0]].copy()
                    ensemble[columns] = average
                    available["ensemble"] = ensemble
                    scores = score(ensemble.true, average.argmax(axis=1), classes)
                    ensemble_rows.append({**common, **scores, **{f"{m}_predictions_sha256": hashes[m] for m in MEMBERS}})
                if dataset == "figshare":
                    for model, table in available.items():
                        slice_scores = score(table.true, table[columns].to_numpy().argmax(axis=1), classes)
                        patients = patient_scores(table, columns, classes)
                        patient_rows.append({
                            **common, "model": model, "n_patients": patients.pop("n_patients"),
                            **{f"slice_{key}": value for key, value in slice_scores.items()},
                            **{f"patient_{key}": value for key, value in patients.items()},
                            "predictions_sha256": hashes.get(model, "|".join(hashes.values())),
                        })
    tables = ensure_dir(output / "tables")
    pd.DataFrame(patient_rows, columns=[
        "cohort", "dataset", "fold", "seed", "split_sha256", "n_slices", "model", "n_patients",
        "slice_accuracy", "slice_macro_f1", "patient_accuracy", "patient_macro_f1", "predictions_sha256",
    ]).to_csv(tables / f"{cohort}_patient_per_run.csv", index=False)
    pd.DataFrame(ensemble_rows, columns=[
        "cohort", "dataset", "fold", "seed", "split_sha256", "n_slices", "accuracy", "macro_f1",
        *(f"{model}_predictions_sha256" for model in MEMBERS),
    ]).to_csv(tables / f"{cohort}_ensemble_per_run.csv", index=False)
    return patient_rows, ensemble_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", help="Directory with training metrics and predictions; repeat for distinct runs.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--cohort", choices=("benchmark", "pilot"), required=True)
    args = parser.parse_args()
    patient, ensemble = run(args.source or [Path("results")], args.output, args.cohort)
    print(f"Scored {len(patient)} patient-level runs and {len(ensemble)} matched ensembles.")
