"""Experiment E05 (Data & ML): Custom CNN leakage-inflation runner and aggregator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.splitting import REVIEWED_FIGSHARE_CV
from src.evaluation.compare import load_predictions
from src.evaluation.study import study_manifest
from src.training.train_cnn import train_and_evaluate
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json, sha256_file

E05_RUN_SPECS = [
    ("figshare", f"data/manifests/{REVIEWED_FIGSHARE_CV}", "patient_reviewed", [0, 1, 2, 3, 4]),
    ("kaggle", "data/manifests/splits_kaggle_grouped.csv", "grouped", [0]),
    ("kaggle", "data/manifests/splits_kaggle_official.csv", "official", [0]),
    ("figshare", "data/manifests/splits_figshare_imagelevel.csv", "imagelevel", [0, 1, 2, 3, 4]),
    ("kaggle", "data/manifests/splits_kaggle_imagelevel.csv", "imagelevel", [0]),
]


def _read_completed_run(
    results_dir: Path, run_id: str, cfg: dict[str, Any], split_digest: str,
    *, external: bool = False,
) -> dict[str, Any] | None:
    metrics_file = results_dir / "metrics" / f"{run_id}.json"
    predictions_file = results_dir / "predictions" / f"{run_id}.csv"
    if not metrics_file.is_file() or not predictions_file.is_file():
        return None
    data = read_json(metrics_file)
    saved_config = data.get("config") or {}
    config_matches = saved_config == cfg
    if external:
        machine_paths = {"cache_224", "results_dir", "checkpoints_dir"}
        config_matches = (
            {k: v for k, v in saved_config.items() if k not in {"paths", "base_config"}}
            == {k: v for k, v in cfg.items() if k not in {"paths", "base_config"}}
            and {k: v for k, v in saved_config.get("paths", {}).items() if k not in machine_paths}
            == {k: v for k, v in cfg["paths"].items() if k not in machine_paths}
            and data.get("max_epochs") == cfg["training"]["max_epochs"]
        )
    if (
        data.get("run_id") != run_id
        or not config_matches
        or data.get("split_sha256") != split_digest
        or data.get("predictions_sha256") != sha256_file(predictions_file)
    ):
        return None
    return data


def _external_grouped_runs(source: Path, cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Verify grouped receipts from another machine against the frozen test membership."""
    if not (source / "metrics").is_dir() or not (source / "predictions").is_dir():
        raise ValueError(f"Expected metrics and predictions directories in {source}")
    verified = {}
    for dataset, split_file, tag, folds in E05_RUN_SPECS:
        if tag not in ("grouped", "patient_reviewed"):
            continue
        path = resolve_path(split_file)
        digest = sha256_file(path)
        assignments = pd.read_csv(path).query("split == 'test'")
        manifest = study_manifest(dataset).rename(columns={"group_id": "group"})
        classes = cfg["datasets"][dataset]["classes"]
        for fold in folds:
            test = manifest.loc[assignments.loc[assignments.fold == fold, "image_id"]]
            for seed in cfg["training"]["seeds"]:
                run_id = f"{dataset}_cnn_{tag}_s{seed}_f{fold}"
                if not (source / "metrics" / f"{run_id}.json").exists():
                    continue
                record = _read_completed_run(source, run_id, cfg, digest, external=True)
                if record is None or (
                    record.get("dataset"), record.get("split_tag"), record.get("fold"),
                    record.get("seed"), record.get("class_names"),
                ) != (dataset, tag, fold, seed, classes):
                    raise ValueError(f"External grouped receipt does not match E05: {run_id}")
                load_predictions(source / "predictions" / f"{run_id}.csv", record, test)
                verified[run_id] = record
    return verified


def aggregate_e05_results(
    results_dir: str | Path = "results",
    config_path: str | Path = "configs/cnn.yaml",
    *,
    external_runs: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Aggregate real Custom CNN metrics JSON files in results/metrics/ into E02 & E05 tables."""
    root = get_project_root()
    res_root = resolve_path(results_dir, root)
    metrics_dir = res_root / "metrics"
    tables_dir = ensure_dir(res_root / "tables")
    figures_dir = ensure_dir(res_root / "figures")

    cfg = json.loads(json.dumps(load_config(config_path)))
    seeds = [int(seed) for seed in cfg["training"]["seeds"]]
    rows: list[dict[str, Any]] = []
    for dataset, split_file, tag, folds in E05_RUN_SPECS:
        split_digest = sha256_file(root / split_file)
        for fold in folds:
            for seed in seeds:
                run_id = f"{dataset}_cnn_{tag}_s{seed}_f{fold}"
                data = _read_completed_run(res_root, run_id, cfg, split_digest)
                if data is not None:
                    rows.append(_summarize_run(data, source="local"))
                elif external_runs and run_id in external_runs:
                    rows.append(_summarize_run(external_runs[run_id], source="external_grouped"))
    if not rows:
        print(f"No matching Custom CNN runs in {metrics_dir} yet.")
        return pd.DataFrame()

    return _write_summaries(pd.DataFrame(rows), cfg, seeds, tables_dir, figures_dir)


def _summarize_run(data: dict[str, Any], *, source: str = "local") -> dict[str, Any]:
    tm = data["test_metrics"]
    ms = data["model_stats"]
    row: dict[str, Any] = {
        "run_id": data["run_id"],
        "dataset": data["dataset"],
        "split_tag": data["split_tag"],
        "fold": data["fold"],
        "seed": data["seed"],
        "source": source,
        "device": data.get("device"),
        "predictions_sha256": data.get("predictions_sha256"),
        "accuracy": tm["accuracy"],
        "macro_f1": tm["macro_f1"],
        "balanced_accuracy": tm["balanced_accuracy"],
        "weighted_f1": tm["weighted_f1"],
        "roc_auc_ovr": tm.get("roc_auc_ovr"),
        "brier_score": tm["brier_score"],
        "ece_15": tm["ece_15"],
        "params": ms["total_params"],
        "inference_ms": ms["inference_ms_batch1"],
    }
    for cname, cmetrics in tm["per_class"].items():
        row[f"f1_{cname}"] = cmetrics["f1"]
        row[f"recall_{cname}"] = cmetrics["recall"]
    return row

def _write_summaries(
    runs_df: pd.DataFrame, cfg: dict[str, Any], seeds: list[int], tables_dir: Path, figures_dir: Path,
) -> pd.DataFrame:
    runs_df.to_csv(tables_dir / "e02_cnn_per_run.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    metric_cols = ["accuracy", "macro_f1", "balanced_accuracy", "ece_15", "brier_score"]
    for key, grp in runs_df.groupby(["dataset", "split_tag"]):
        ds, tag = cast(tuple[str, str], key)
        entry: dict[str, Any] = {
            "dataset": ds,
            "split_tag": tag,
            "n_runs": int(len(grp)),
            "params": int(np.asarray(grp["params"]).flat[0]),
            "inference_ms_mean": float(np.mean(np.asarray(grp["inference_ms"], dtype=float))),
        }
        for col in metric_cols:
            vals = np.asarray(grp[col], dtype=float)
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(entry)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "e02_cnn_summary.csv", index=False)

    # Publish E05 comparisons only after both regimes have every planned seed and fold.
    e05_rows: list[dict[str, Any]] = []
    for ds, clean_tag, leaky_tag in [
        ("figshare", "patient_reviewed", "imagelevel"),
        ("kaggle", "grouped", "imagelevel"),
    ]:
        c_sub = summary_df[(summary_df["dataset"] == ds) & (summary_df["split_tag"] == clean_tag)]
        l_sub = summary_df[(summary_df["dataset"] == ds) & (summary_df["split_tag"] == leaky_tag)]
        folds = next(folds for dataset, _, tag, folds in E05_RUN_SPECS if dataset == ds and tag == clean_tag)
        expected_runs = len(folds) * len(seeds)
        if c_sub.empty or l_sub.empty:
            continue
        c_row, l_row = c_sub.iloc[0], l_sub.iloc[0]
        if c_row["n_runs"] != expected_runs or l_row["n_runs"] != expected_runs:
            continue
        comparison = {
            "dataset": ds,
            "clean_split": clean_tag,
            "leaky_split": leaky_tag,
            "clean_acc_mean": c_row["accuracy_mean"],
            "leaky_acc_mean": l_row["accuracy_mean"],
            "delta_acc": l_row["accuracy_mean"] - c_row["accuracy_mean"],
            "clean_macro_f1_mean": c_row["macro_f1_mean"],
            "leaky_macro_f1_mean": l_row["macro_f1_mean"],
            "delta_macro_f1": l_row["macro_f1_mean"] - c_row["macro_f1_mean"],
        }
        dataset_runs = runs_df.loc[runs_df["dataset"] == ds]
        for label in cfg["datasets"][ds]["classes"]:
            per_split = dataset_runs.groupby("split_tag")[f"f1_{label}"].mean()
            comparison[f"delta_f1_{label}"] = per_split[leaky_tag] - per_split[clean_tag]
        e05_rows.append(comparison)

    e05_df = pd.DataFrame(e05_rows)
    if not e05_df.empty:
        e05_df.to_csv(tables_dir / "e05_leakage_inflation_cnn.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        melted = e05_df.melt(
            id_vars=["dataset"],
            value_vars=["clean_macro_f1_mean", "leaky_macro_f1_mean"],
            var_name="Split Regime",
            value_name="Macro-F1",
        )
        sns.barplot(data=melted, x="dataset", y="Macro-F1", hue="Split Regime", ax=ax)
        ax.set_title("Experiment E05: Leakage Inflation on Custom CNN (Macro-F1)")
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        fig.savefig(figures_dir / "e05_leakage_inflation_cnn.png", dpi=150)
        plt.close(fig)

    print(f"Aggregated {len(runs_df)} Custom CNN runs -> {tables_dir / 'e02_cnn_summary.csv'}")
    if not e05_df.empty:
        print("E05 Leakage Inflation Summary:")
        print(e05_df.to_string(index=False))
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or aggregate Custom CNN Experiments E02 & E05.")
    parser.add_argument("--config", default="configs/cnn.yaml")
    parser.add_argument("--run", action="store_true", help="Execute all E02 + E05 training runs across 3 seeds.")
    parser.add_argument("--aggregate-only", action="store_true", help="Only aggregate existing results/metrics/*.json.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dataset", choices=("figshare", "kaggle"), help="Train only the selected dataset.")
    parser.add_argument("--split-tag", choices=tuple(dict.fromkeys(spec[2] for spec in E05_RUN_SPECS)),
                        help="Train only the selected evaluation regime.")
    parser.add_argument("--fold", type=int, help="Train only the selected fold.")
    parser.add_argument("--seed", type=int, help="Train only the selected configured seed.")
    parser.add_argument("--resume", action="store_true", help="Skip verified runs and resume saved training epochs.")
    parser.add_argument("--reuse-grouped-from", type=Path, help="Reuse verified grouped runs from a directory containing metrics and predictions.")
    args = parser.parse_args()

    cfg = json.loads(json.dumps(load_config(args.config)))
    if args.run and args.reuse_grouped_from and not args.resume:
        parser.error("--reuse-grouped-from requires --resume when training.")
    external_runs = _external_grouped_runs(resolve_path(args.reuse_grouped_from), cfg) if args.reuse_grouped_from else {}
    if args.run:
        seeds = [int(s) for s in cfg["training"]["seeds"]]
        if args.seed is not None:
            if args.seed not in seeds:
                parser.error("--seed must be one of the configured training seeds.")
            seeds = [args.seed]
        root = get_project_root()
        results_dir = resolve_path(cfg["paths"]["results_dir"], root)
        manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
        frozen_hashes = read_json(manifests_dir / "splits_hashes.json")
        for name, digest in frozen_hashes.items():
            if sha256_file(manifests_dir / name) != digest:
                parser.error(f"Frozen split checksum mismatch: {name}. Restore the tracked file before running.")
        specs = [
            spec for spec in E05_RUN_SPECS
            if (args.dataset is None or spec[0] == args.dataset)
            and (args.split_tag is None or spec[2] == args.split_tag)
            and (args.fold is None or args.fold in spec[3])
        ]
        if not specs:
            parser.error("The dataset, split tag, and fold do not identify an evaluation run.")
        for dataset_name, split_file, tag, folds in specs:
            split_digest = sha256_file(root / split_file)
            for fold in folds:
                if args.fold is not None and fold != args.fold:
                    continue
                for seed in seeds:
                    run_id = f"{dataset_name}_cnn_{tag}_s{seed}_f{fold}"
                    if args.resume and _read_completed_run(results_dir, run_id, cfg, split_digest) is not None:
                        print(f"Skipping completed run {run_id}")
                        continue
                    if run_id in external_runs:
                        print(f"Reusing verified grouped run {run_id} from {args.reuse_grouped_from}")
                        continue
                    train_and_evaluate(
                        config_path=args.config,
                        dataset_name=dataset_name,
                        split_file=split_file,
                        fold=fold,
                        seed=seed,
                        device_arg=args.device,
                        out_dir=results_dir,
                        checkpoint_dir=cfg["paths"]["checkpoints_dir"],
                        resume_training=args.resume,
                    )
    aggregate_e05_results(cfg["paths"]["results_dir"], args.config, external_runs=external_runs)


if __name__ == "__main__":
    main()
