"""Multi-model Kaggle benchmark runner & aggregator across the 4 modern architectures."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from src.models.kaggle_models import list_kaggle_models
from src.training.train_kaggle_models import train_and_evaluate_kaggle
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json

DEFAULT_CONFIGS: dict[str, str] = {
    "cnn": "configs/cnn.yaml",
    "resnet18": "configs/resnet18.yaml",
    "mobilenetv2": "configs/mobilenetv2.yaml",
    "convnextv2_tiny": "configs/convnextv2_tiny.yaml",
    "medvit_v2": "configs/medvit_v2.yaml",
    "mobilenetv4_conv_medium": "configs/mobilenetv4_conv_medium.yaml",
    "dinov3_convnext_tiny": "configs/dinov3_convnext_tiny.yaml",
}


def aggregate_kaggle_metrics(
    metrics_dir: Path,
    out_csv: Path,
    models: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate per-run Kaggle model metrics JSONs into a clean summary CSV."""
    target_models = set(models or list_kaggle_models())
    rows: list[dict[str, Any]] = []
    for json_file in sorted(metrics_dir.glob("kaggle_*.json")):
        payload = read_json(json_file)
        mname = str(payload.get("model", ""))
        if mname not in target_models:
            continue
        tm = payload.get("test_metrics", {})
        ms = payload.get("model_stats", {})
        rows.append(
            {
                "run_id": payload.get("run_id"),
                "model": mname,
                "split_tag": payload.get("split_tag"),
                "seed": payload.get("seed"),
                "pretrained": payload.get("pretrained"),
                "accuracy": tm.get("accuracy"),
                "macro_f1": tm.get("macro_f1"),
                "balanced_accuracy": tm.get("balanced_accuracy"),
                "roc_auc_ovr": tm.get("roc_auc_ovr"),
                "ece_15": tm.get("ece_15"),
                "brier_score": tm.get("brier_score"),
                "total_params": ms.get("total_params"),
                "inference_ms_batch1": ms.get("inference_ms_batch1"),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        ensure_dir(out_csv.parent)
        df.to_csv(out_csv, index=False)
        return df

    summary_rows: list[dict[str, Any]] = []
    metric_cols = ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc_ovr", "ece_15", "brier_score"]
    for key, grp in df.groupby(["model", "split_tag"]):
        mname, split_tag = cast(tuple[str, str], key)
        entry: dict[str, Any] = {
            "model": mname,
            "split_tag": split_tag,
            "n_runs": int(len(grp)),
            "total_params": int(np.asarray(grp["total_params"], dtype=int)[0]),
            "inference_ms_batch1": float(np.asarray(grp["inference_ms_batch1"], dtype=float).mean()),
        }
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            entry[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            entry[f"{col}_std"] = float(np.std(vals, ddof=0)) if len(vals) else float("nan")
        summary_rows.append(entry)

    summary_df = pd.DataFrame(summary_rows).sort_values(["split_tag", "macro_f1_mean"], ascending=[True, False])
    ensure_dir(out_csv.parent)
    summary_df.to_csv(out_csv, index=False)
    print(f"Wrote benchmark summary -> {out_csv} ({len(summary_df)} rows)")
    return summary_df


def run_benchmark(
    models: list[str],
    seeds: list[int],
    split_file: str | None = None,
    epochs: int | None = None,
    no_pretrained: bool = False,
    smoke_test: bool = False,
    run_medcam: bool = False,
    out_dir: str = "results",
    checkpoint_dir: str = "checkpoints",
    device: str = "auto",
) -> pd.DataFrame:
    """Run training across selected Kaggle models and seeds, then aggregate results."""
    root = get_project_root()
    out_root = resolve_path(out_dir, root)

    for model_name in models:
        cfg_rel = DEFAULT_CONFIGS[model_name]
        cfg = load_config(cfg_rel)
        model_seeds = seeds or [int(s) for s in cfg["training"].get("seeds", [42])]
        for s in model_seeds:
            train_and_evaluate_kaggle(
                config_path=cfg_rel,
                model_name_override=model_name,
                split_file_override=split_file,
                seed=int(s),
                max_epochs_override=epochs,
                pretrained_override=False if no_pretrained else None,
                out_dir=out_dir,
                checkpoint_dir=checkpoint_dir,
                device_arg=device,
                smoke_test=smoke_test,
                run_medcam=run_medcam,
            )

    return aggregate_kaggle_metrics(
        metrics_dir=out_root / "metrics",
        out_csv=out_root / "tables" / "kaggle_models_summary.csv",
        models=models,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or aggregate multi-model Kaggle Brain MRI benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list_kaggle_models(),
        default=list_kaggle_models(),
        help="Models to include.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[], help="Seed override list.")
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-medcam", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    root = get_project_root()
    out_root = resolve_path(args.out_dir, root)

    if args.aggregate_only:
        aggregate_kaggle_metrics(
            metrics_dir=out_root / "metrics",
            out_csv=out_root / "tables" / "kaggle_models_summary.csv",
            models=args.models,
        )
    else:
        run_benchmark(
            models=args.models,
            seeds=args.seeds,
            split_file=args.split_file,
            epochs=args.epochs,
            no_pretrained=bool(args.no_pretrained),
            smoke_test=bool(args.smoke_test),
            run_medcam=bool(args.run_medcam),
            out_dir=args.out_dir,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
        )


if __name__ == "__main__":
    main()
