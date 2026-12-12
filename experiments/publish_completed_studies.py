"""Publish compact, checksum-verified results from completed BrainScan runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from src.utils.io import sha256_file


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def receipt(root, row_id, frozen, *, checkpoint_required=True):
    record = read_json(root / "metrics" / f"{row_id}.json")
    split_key = Path(record["split_file"]).name
    if record["run_id"] != row_id or frozen[split_key] != record["split_sha256"]:
        raise ValueError(f"Run ID or frozen split mismatch: {row_id}")
    if sha256_file(root / "predictions" / f"{row_id}.csv") != record["predictions_sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {row_id}")
    checkpoint = root / "checkpoints" / f"{row_id}_best.pt"
    if checkpoint_required and sha256_file(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {row_id}")
    return record


def plot_split_effect(cnn_rows, resnet_summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = []
    for dataset, label, grouped_tag in (
        ("figshare", "Figshare · Custom CNN", "patient_reviewed"),
        ("kaggle", "Kaggle · Custom CNN", "grouped"),
    ):
        rows = [r for r in cnn_rows if r["dataset"] == dataset]
        grouped = {(r["fold"], r["seed"]): float(r["macro_f1"]) for r in rows if r["split_tag"] == grouped_tag}
        image_level = {(r["fold"], r["seed"]): float(r["macro_f1"]) for r in rows if r["split_tag"] == "imagelevel"}
        if set(grouped) != set(image_level) or len(grouped) != (15 if dataset == "figshare" else 3):
            raise ValueError(f"Incomplete matched CNN comparison for {dataset}")
        comparisons.append((label, len(grouped), mean(image_level[key] - grouped[key] for key in grouped)))
    resnet = next(row for row in resnet_summary if row["metric"] == "macro_f1")
    comparisons.append(("Figshare · ResNet18", resnet["n_pairs"], resnet["delta_mean"]))
    fig, axis = plt.subplots(figsize=(8, 3.3), layout="constrained")
    positions = list(range(len(comparisons)))
    deltas = [100 * delta for _, _, delta in comparisons]
    axis.barh(positions, deltas, color="#13767d", height=.46)
    axis.set_yticks(positions, [f"{label} ({pairs} pairs)" for label, pairs, _ in comparisons])
    axis.invert_yaxis()
    axis.set_xlim(min(0, min(deltas) - .5), max(0, max(deltas)) + 1.0)
    axis.set_xlabel("Macro-F1 change in percentage points")
    axis.set_title("E05 · Image-level minus grouped split")
    for y, value in zip(positions, deltas):
        axis.text(value + .10, y, f"{value:+.2f}", va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def publish(cnn, imported, future, output, figure):
    manifests = Path("data/manifests")
    frozen = read_json(manifests / "splits_hashes.json")
    for filename, digest in frozen.items():
        if sha256_file(manifests / filename) != digest:
            raise ValueError(f"Frozen manifest checksum mismatch: {filename}")
    cnn_rows = read_rows(cnn / "tables/e02_cnn_per_run.csv")
    if len({r["run_id"] for r in cnn_rows}) != 39 or len(cnn_rows) != 39:
        raise ValueError("Expected 39 unique Custom CNN receipts.")
    for row in cnn_rows:
        external = row["source"] == "external_grouped"
        r = receipt(imported if external else cnn, row["run_id"], frozen, checkpoint_required=not external)
        if row["predictions_sha256"] != r["predictions_sha256"]:
            raise ValueError(f"Published CNN row does not match its receipt: {row['run_id']}")
        for key in ("accuracy", "macro_f1"):
            if abs(float(row[key]) - r["test_metrics"][key]) > 1e-12:
                raise ValueError(f"Published CNN {key} differs from its receipt.")

    runs = read_rows(future / "resnet18-results/tables/e05_resnet18_figshare_runs.csv")
    protocols = ("patient_reviewed", "imagelevel")
    pairs = [(str(fold), str(seed)) for fold in range(5) for seed in (42, 123, 2026)]
    expected = {(regime, *pair) for regime in protocols for pair in pairs}
    if {(r["regime"], r["fold"], r["seed"]) for r in runs} != expected or len(runs) != len(expected):
        raise ValueError("Expected 30 unique ResNet18 E05 receipts.")
    metrics = ("accuracy", "macro_f1", "f1_glioma", "f1_meningioma", "f1_pituitary")
    scored = {}
    for row in runs:
        run_id = f"figshare_resnet18_{row['regime']}_s{row['seed']}_f{row['fold']}"
        record = receipt(future / "resnet18-results", run_id, frozen)
        values = record["test_metrics"]
        scores = {key: values[key] for key in metrics[:2]}
        scores.update({key: values["per_class"][key.removeprefix("f1_")]["f1"] for key in metrics[2:]})
        for key, value in scores.items():
            if abs(float(row[key]) - value) > 1e-12:
                raise ValueError(f"Published ResNet18 {key} differs from its receipt.")
        scored[row["regime"], row["fold"], row["seed"]] = scores
        row.update(device=record["device"], predictions_sha256=record["predictions_sha256"],
                   checkpoint_sha256=record["checkpoint_sha256"])

    resnet_summary = []
    for metric in metrics:
        grouped, image_level = ([scored[regime, *pair][metric] for pair in pairs] for regime in protocols)
        changes = [image - group for group, image in zip(grouped, image_level)]
        resnet_summary.append({
            "metric": metric, "patient_grouped_mean": mean(grouped), "image_level_mean": mean(image_level),
            "delta_mean": mean(changes), "delta_sd_across_matched_runs": stdev(changes), "n_pairs": len(changes),
        })

    efficient = []
    for dataset, regime, folds in (("figshare", "patient_reviewed", range(5)), ("kaggle", "grouped", range(1))):
        for fold in folds:
            for seed in (42, 123, 2026):
                run_id = f"{dataset}_efficientnet_b0_{regime}_s{seed}_f{fold}"
                r = receipt(future / "efficientnet-results", run_id, frozen)
                efficient.append({
                    **{key: r[key] for key in (
                        "run_id", "dataset", "split_tag", "fold", "seed", "device",
                        "split_sha256", "predictions_sha256", "checkpoint_sha256",
                    )},
                    **{key: r["test_metrics"][key] for key in (
                        "accuracy", "macro_f1", "balanced_accuracy", "ece_15",
                    )},
                    **{key: r["model_stats"][key] for key in (
                        "total_params", "inference_ms_batch1", "checkpoint_size_mb",
                    )},
                })
    efficient_summary = []
    for dataset in ("figshare", "kaggle"):
        selected = [r for r in efficient if r["dataset"] == dataset]
        entry = {"dataset": dataset, "runs": len(selected)}
        for key in ("accuracy", "macro_f1", "balanced_accuracy", "ece_15", "inference_ms_batch1"):
            values = [r[key] for r in selected]
            entry.update({f"{key}_mean": mean(values), f"{key}_sd": stdev(values)})
        efficient_summary.append(entry)

    pilots = [read_json(future / f"{name}_f0_s42.json") for name in (
        "e10", "e11", "e12-vae", "e12-diffusion", "vit",
    )]
    if any(r["smoke"] or r["split_sha256"] != frozen["splits_figshare_patient_reviewed.csv"] for r in pilots):
        raise ValueError("Optional results must use the full frozen Figshare fold.")

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "e05_cnn_runs.csv", cnn_rows)
    write_rows(output / "e05_resnet18_figshare_runs.csv", runs)
    write_rows(output / "e05_resnet18_figshare_summary.csv", resnet_summary)
    write_rows(output / "efficientnet_b0_runs.csv", efficient)
    write_rows(output / "efficientnet_b0_summary.csv", efficient_summary)
    (output / "future_work_figshare.json").write_text(json.dumps(pilots, indent=2) + "\n", encoding="utf-8")
    if figure is not None:
        plot_split_effect(cnn_rows, resnet_summary, figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--reuse-grouped-from", type=Path, required=True)
    parser.add_argument("--future", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    parser.add_argument("--figure", type=Path, help="Write the E05 macro-F1 change chart to this image path.")
    args = parser.parse_args()
    publish(args.cnn, args.reuse_grouped_from, args.future, args.output, args.figure)
