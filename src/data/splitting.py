"""Frozen grouped and image-level splitting module (Phase 3)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json, sha256_file, write_json

REVIEWED_FIGSHARE_CV = "splits_figshare_patient_reviewed.csv"
REVIEWED_FIGSHARE_DEMO = "splits_figshare_patient_reviewed_demo.csv"


def figshare_review_groups(patient_ids: pd.Series) -> pd.Series:
    """Keep related suffixed Figshare case IDs together after auditing pHash matches."""
    return patient_ids.str.replace(r"^(MR\d+)[A-Z]$", r"\1", regex=True)


def assert_no_group_overlap(
    df: pd.DataFrame,
    split_col: str = "split",
    group_col: str = "group_id",
) -> None:
    """Assert that no group_id or patient_id appears in more than one split within a fold."""
    if "fold" in df.columns:
        for fold_val, sub in df.groupby("fold"):
            n = cast(pd.Series, sub.groupby(group_col)[split_col].nunique())
            bad = cast(pd.Series, n.loc[n > 1])
            assert bad.empty, (
                f"Fold {fold_val}: {len(bad)} {group_col} values span multiple splits: "
                f"{bad.index.tolist()[:5]}"
            )
    else:
        n = cast(pd.Series, df.groupby(group_col)[split_col].nunique())
        bad = cast(pd.Series, n.loc[n > 1])
        assert bad.empty, f"{len(bad)} {group_col} values span multiple splits"


def make_cv_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    group_col: str | None = "group_id",
) -> pd.DataFrame:
    """Generate K-fold train/val/test assignments (each fold k: test=k, val=(k+1)%K)."""
    df_reset = df.reset_index(drop=True)
    fold_assign = pd.Series(-1, index=df_reset.index, dtype=int)

    if group_col is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(df_reset, df_reset["label_id"], df_reset[group_col])
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(df_reset, df_reset["label_id"])

    for k, (_, te_idx) in enumerate(iterator):
        fold_assign.iloc[te_idx] = k

    rows: list[pd.DataFrame] = []
    for k in range(n_splits):
        val_k = (k + 1) % n_splits
        split_arr = pd.Series("train", index=df_reset.index)
        split_arr[fold_assign == val_k] = "val"
        split_arr[fold_assign == k] = "test"
        rows.append(
            pd.DataFrame(
                {
                    "image_id": df_reset["image_id"].to_numpy(),
                    "split": split_arr.to_numpy(),
                    "fold": k,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_single_holdout_split(
    df: pd.DataFrame,
    n_splits: int = 7,
    seed: int = 42,
    group_col: str | None = "group_id",
    fold_id: int = 0,
) -> pd.DataFrame:
    """Create a ~71/14/14 train/val/test split using StratifiedGroupKFold or StratifiedKFold."""
    df_reset = df.reset_index(drop=True)
    fold_assign = pd.Series(-1, index=df_reset.index, dtype=int)

    if group_col is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(df_reset, df_reset["label_id"], df_reset[group_col])
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(df_reset, df_reset["label_id"])

    for k, (_, te_idx) in enumerate(iterator):
        fold_assign.iloc[te_idx] = k

    split_arr = pd.Series("train", index=df_reset.index)
    split_arr[fold_assign == 1] = "val"
    split_arr[fold_assign == 0] = "test"
    return pd.DataFrame(
        {
            "image_id": df_reset["image_id"].to_numpy(),
            "split": split_arr.to_numpy(),
            "fold": fold_id,
        }
    )


def make_kaggle_official_clean_split(
    kag_df: pd.DataFrame,
    seed: int = 42,
    n_train_val_folds: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep official Testing after removing test images whose group_id appears in Training."""
    train_pool = cast(pd.DataFrame, kag_df.loc[kag_df["orig_split"] == "Training"].copy()).reset_index(drop=True)
    test_pool = cast(pd.DataFrame, kag_df.loc[kag_df["orig_split"] == "Testing"].copy()).reset_index(drop=True)

    train_groups = set(cast(pd.Series, train_pool["group_id"]).unique().tolist())
    leaked_mask = cast(pd.Series, test_pool["group_id"]).isin(train_groups)
    removed_test_df = cast(
        pd.DataFrame,
        test_pool.loc[leaked_mask, ["image_id", "label", "group_id", "path"]].copy(),
    )
    clean_test_df = cast(pd.DataFrame, test_pool.loc[~leaked_mask].copy()).reset_index(drop=True)

    # Split official Training into train (~85.7%) and val (~14.3%) by group_id
    sgkf = StratifiedGroupKFold(n_splits=n_train_val_folds, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(train_pool, train_pool["label_id"], train_pool["group_id"]))
    tr_split = pd.Series("train", index=train_pool.index)
    tr_split.iloc[val_idx] = "val"

    train_val_out = pd.DataFrame(
        {
            "image_id": train_pool["image_id"].to_numpy(),
            "split": tr_split.to_numpy(),
            "fold": 0,
        }
    )
    test_out = pd.DataFrame(
        {
            "image_id": clean_test_df["image_id"].to_numpy(),
            "split": "test",
            "fold": 0,
        }
    )
    return pd.concat([train_val_out, test_out], ignore_index=True), removed_test_df


def _summarize_split(
    split_df: pd.DataFrame,
    manifest_sub: pd.DataFrame,
    split_name: str,
    group_col: str,
) -> list[dict[str, Any]]:
    merged = split_df.merge(
        cast(pd.DataFrame, manifest_sub[["image_id", "label", group_col]]),
        on="image_id",
        how="left",
    )
    rows: list[dict[str, Any]] = []
    for key, grp in merged.groupby(["fold", "split", "label"]):
        fold, sp, lbl = cast(tuple[Any, str, str], key)
        rows.append(
            {
                "split_file": split_name,
                "fold": int(fold),
                "split": sp,
                "label": lbl,
                "n_images": int(len(grp)),
                "n_unique_groups": int(cast(pd.Series, grp[group_col]).nunique()),
            }
        )
    return rows


def generate_all_splits(
    config_path: str | Path = "configs/audit.yaml",
    force_regenerate: bool = False,
) -> dict[str, str]:
    """Generate and freeze all Figshare and Kaggle splits with SHA-256 verification."""
    cfg = load_config(config_path)
    root = get_project_root()
    seed = int(cfg["primary_seed"])

    manifests_dir = ensure_dir(resolve_path(cfg["paths"]["manifests_dir"], root))
    manifest_df = pd.read_csv(
        resolve_path(cfg["audit"]["outputs"]["dataset_manifest"], root),
        dtype={"patient_id": str},
    )
    valid = cast(pd.DataFrame, manifest_df.loc[~manifest_df["is_corrupt"]].copy())

    target_files = [
        "splits_figshare_patient.csv",
        "splits_figshare_patient_demo.csv",
        "splits_figshare_imagelevel.csv",
        "splits_figshare_imagelevel_demo.csv",
        "splits_kaggle_grouped.csv",
        "splits_kaggle_imagelevel.csv",
        "splits_kaggle_official.csv",
    ]
    existing = [f for f in target_files if (manifests_dir / f).exists()]
    if existing and not force_regenerate:
        raise FileExistsError(
            f"Frozen split files already exist ({existing}). "
            "Refusing to regenerate silently. Pass --force-regenerate only if intentional."
        )

    fig_df = cast(pd.DataFrame, valid.loc[valid["dataset"] == "figshare"].copy()).reset_index(drop=True)
    kag_df = cast(pd.DataFrame, valid.loc[valid["dataset"] == "kaggle"].copy()).reset_index(drop=True)

    # 1. Figshare splits
    fig_patient_cv = make_cv_splits(fig_df, n_splits=5, seed=seed, group_col="patient_id")
    fig_patient_demo = make_single_holdout_split(fig_df, n_splits=7, seed=seed, group_col="patient_id", fold_id=0)
    fig_img_cv = make_cv_splits(fig_df, n_splits=5, seed=seed, group_col=None)
    fig_img_demo = make_single_holdout_split(fig_df, n_splits=7, seed=seed, group_col=None, fold_id=0)

    # Verify zero patient_id overlap on grouped Figshare splits
    for sp_df in (fig_patient_cv, fig_patient_demo):
        merged = sp_df.merge(cast(pd.DataFrame, fig_df[["image_id", "patient_id", "group_id"]]), on="image_id", how="left")
        assert_no_group_overlap(merged, split_col="split", group_col="patient_id")
        assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    # 2. Kaggle splits
    kag_grouped = make_single_holdout_split(kag_df, n_splits=7, seed=seed, group_col="group_id", fold_id=0)
    kag_img = make_single_holdout_split(kag_df, n_splits=7, seed=seed, group_col=None, fold_id=0)
    kag_official, removed_test_df = make_kaggle_official_clean_split(kag_df, seed=seed, n_train_val_folds=7)

    # Verify zero group_id overlap on grouped Kaggle splits
    for sp_df in (kag_grouped, kag_official):
        merged = sp_df.merge(cast(pd.DataFrame, kag_df[["image_id", "group_id"]]), on="image_id", how="left")
        assert_no_group_overlap(merged, split_col="split", group_col="group_id")

    split_map: dict[str, tuple[pd.DataFrame, pd.DataFrame, str]] = {
        "splits_figshare_patient.csv": (fig_patient_cv, fig_df, "patient_id"),
        "splits_figshare_patient_demo.csv": (fig_patient_demo, fig_df, "patient_id"),
        "splits_figshare_imagelevel.csv": (fig_img_cv, fig_df, "patient_id"),
        "splits_figshare_imagelevel_demo.csv": (fig_img_demo, fig_df, "patient_id"),
        "splits_kaggle_grouped.csv": (kag_grouped, kag_df, "group_id"),
        "splits_kaggle_imagelevel.csv": (kag_img, kag_df, "group_id"),
        "splits_kaggle_official.csv": (kag_official, kag_df, "group_id"),
    }

    hashes_path = manifests_dir / "splits_hashes.json"
    hashes: dict[str, str] = read_json(hashes_path) if hashes_path.is_file() else {}
    summary_rows: list[dict[str, Any]] = []
    for fname, (sp_df, sub_manifest, gcol) in split_map.items():
        out_path = manifests_dir / fname
        sp_df.to_csv(out_path, index=False, lineterminator="\n")
        hashes[fname] = sha256_file(out_path)
        summary_rows.extend(_summarize_split(sp_df, sub_manifest, fname, gcol))

    removed_out = manifests_dir / "kaggle_official_removed_test.csv"
    removed_test_df.to_csv(removed_out, index=False, lineterminator="\n")
    hashes["kaggle_official_removed_test.csv"] = sha256_file(removed_out)

    write_json(hashes, hashes_path)

    counts_df = pd.DataFrame(summary_rows)
    counts_out = resolve_path("results/tables/split_class_counts.csv", root)
    ensure_dir(counts_out.parent)
    counts_df.to_csv(counts_out, index=False)

    print(f"Generated and froze {len(split_map)} split manifests -> {manifests_dir}")
    print(f"Removed {len(removed_test_df)} leaked Testing images in splits_kaggle_official.csv")
    for fname, digest in hashes.items():
        print(f"  {fname}: sha256={digest[:16]}...")
    print("\nClass & group counts (fold 0 summary):")
    fold0 = cast(pd.DataFrame, counts_df.loc[counts_df["fold"] == 0]).pivot_table(
        index=["split_file", "split"], columns="label", values="n_images", fill_value=0
    )
    print(fold0.to_string())
    return hashes


def freeze_reviewed_figshare_splits(config_path: str | Path = "configs/audit.yaml") -> None:
    """Add reviewed Figshare splits without overwriting the original seven manifests."""
    cfg = load_config(config_path)
    root = get_project_root()
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"], root)
    hashes_path = manifests_dir / "splits_hashes.json"
    hashes = read_json(hashes_path)
    for name, digest in hashes.items():
        if sha256_file(manifests_dir / name) != digest:
            raise ValueError(f"Frozen split checksum mismatch: {name}")
    names = (REVIEWED_FIGSHARE_CV, REVIEWED_FIGSHARE_DEMO)
    if any((manifests_dir / name).exists() for name in names):
        raise FileExistsError("The reviewed Figshare splits are already frozen.")

    manifest_path = resolve_path(cfg["audit"]["outputs"]["dataset_manifest"], root)
    manifest = pd.read_csv(manifest_path, dtype={"patient_id": str})
    figshare = manifest.loc[(manifest["dataset"] == "figshare") & ~manifest["is_corrupt"]].copy()
    if figshare["patient_id"].isna().any():
        raise ValueError("A Figshare slice is missing its patient ID.")
    figshare["review_group"] = figshare_review_groups(figshare["patient_id"])
    seed = int(cfg["primary_seed"])
    splits = (
        make_cv_splits(figshare, seed=seed, group_col="review_group"),
        make_single_holdout_split(figshare, seed=seed, group_col="review_group"),
    )
    counts: list[dict[str, Any]] = []
    for name, split in zip(names, splits):
        assignments = split.merge(figshare[["image_id", "patient_id", "review_group"]], on="image_id")
        assert_no_group_overlap(assignments, group_col="patient_id")
        assert_no_group_overlap(assignments, group_col="review_group")
        counts.extend(_summarize_split(split, figshare, name, "review_group"))

    for name, split in zip(names, splits):
        path = manifests_dir / name
        split.to_csv(path, index=False, lineterminator="\n")
        hashes[name] = sha256_file(path)
    write_json(hashes, hashes_path)
    counts_path = root / "results/tables/split_class_counts_reviewed_figshare.csv"
    pd.DataFrame(counts).to_csv(counts_path, index=False, lineterminator="\n")
    print(f"Froze the two reviewed Figshare splits and wrote {counts_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and freeze grouped/image-level dataset splits.")
    parser.add_argument("--config", default="configs/audit.yaml", help="Path to audit config YAML.")
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Explicitly allow overwriting existing frozen split CSVs.",
    )
    parser.add_argument("--review-figshare", action="store_true", help="Freeze additional reviewed Figshare splits.")
    args = parser.parse_args()
    if args.review_figshare:
        freeze_reviewed_figshare_splits(args.config)
    else:
        generate_all_splits(args.config, force_regenerate=args.force_regenerate)


if __name__ == "__main__":
    main()
