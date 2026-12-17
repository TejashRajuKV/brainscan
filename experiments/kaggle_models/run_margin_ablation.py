"""Compare one predeclared margin crop with the unchanged Kaggle training baseline."""

import argparse
from pathlib import Path

from experiments.kaggle_models.publish_evaluation import LABELS, ROOT, SPLIT, classification, frozen_digest, infer_split
from src.training.train_cnn import select_device
from src.training.train_kaggle_models import train_and_evaluate_kaggle
from src.utils.io import read_json, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path, help="New directory for the two independent training runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.05, help="Fraction removed per edge")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--publish-dir", type=Path, default=ROOT / "frontend/public/evaluation")
    args = parser.parse_args()
    if not 0 < args.margin < 0.5:
        parser.error("--margin must be greater than 0 and less than 0.5")
    digest = frozen_digest()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=False)
    runs = {}
    for variant, margin in (("baseline", 0.0), ("crop", args.margin)):
        runs[variant] = train_and_evaluate_kaggle(
            config_path=args.config, split_file_override=SPLIT, fold_override=0, seed=args.seed,
            out_dir=work_dir / variant, checkpoint_dir=work_dir / variant / "checkpoints",
            device_arg=args.device, validation_only=True, margin_crop=margin,
        )
    winner = "crop" if runs["crop"]["validation_macro_f1"] > runs["baseline"]["validation_macro_f1"] else "baseline"
    report = {
        "model": runs[winner]["model"], "seed": args.seed, "split_sha256": digest,
        "margin": args.margin, "selected": winner,
        "validation": {key: value["validation_macro_f1"] for key, value in runs.items()},
        "checkpoint_sha256": sha256_file(runs[winner]["checkpoint"]),
    }
    write_json(report, work_dir / "selection.json")
    scores, labels = infer_split(Path(runs[winner]["checkpoint"]), "test", digest, select_device(args.device), None)
    result = {**read_json(work_dir / "selection.json"), "test": classification(labels, scores.to_numpy(), LABELS)}
    write_json(result, work_dir / "result.json")
    pending = args.publish_dir / "ablation.tmp"
    write_json(result, pending)
    pending.replace(args.publish_dir / "ablation.json")


if __name__ == "__main__":
    main()
