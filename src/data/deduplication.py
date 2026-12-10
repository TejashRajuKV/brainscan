"""Duplicate and leakage audit module (Experiment E01) + EDA/leakage figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.utils.config import get_env_metadata, get_project_root, load_config, resolve_path
from src.utils.io import ensure_dir, read_json, write_json

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    """Disjoint-set (union-find) with path compression and deterministic root tracking."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def components(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]


def hex_hashes_to_uint64(hashes_hex: list[str]) -> np.ndarray:
    """Convert 16-char hex perceptual hash strings into uint64 array."""
    return np.array([int(h, 16) for h in hashes_hex], dtype=np.uint64)


def find_near_dup_pairs(
    hashes_hex: list[str],
    threshold: int,
    chunk_size: int = 512,
) -> list[tuple[int, int, int]]:
    """Find all (i, j, hamming_dist) with i < j and hamming_dist <= threshold."""
    n = len(hashes_hex)
    if n < 2:
        return []
    h_arr = hex_hashes_to_uint64(hashes_hex)
    pairs: list[tuple[int, int, int]] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xor = np.bitwise_xor(h_arr[start:end, None], h_arr[None, :])
        dists = _POPCOUNT_LUT[xor.view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)

        for local_i in range(end - start):
            gi = start + local_i
            row_dists = dists[local_i, gi + 1 :]
            hits = np.where(row_dists <= threshold)[0]
            for offset in hits:
                gj = gi + 1 + int(offset)
                pairs.append((gi, gj, int(row_dists[offset])))
    return pairs


def find_cross_near_dup_pairs(
    hashes_a: list[str],
    hashes_b: list[str],
    threshold: int,
    chunk_size: int = 512,
) -> list[tuple[int, int, int]]:
    """Find all (i_a, j_b, hamming_dist) with hamming_dist <= threshold."""
    na, nb = len(hashes_a), len(hashes_b)
    if na == 0 or nb == 0:
        return []
    arr_a = hex_hashes_to_uint64(hashes_a)
    arr_b = hex_hashes_to_uint64(hashes_b)
    pairs: list[tuple[int, int, int]] = []

    for start in range(0, na, chunk_size):
        end = min(start + chunk_size, na)
        xor = np.bitwise_xor(arr_a[start:end, None], arr_b[None, :])
        dists = _POPCOUNT_LUT[xor.view(np.uint8).reshape(end - start, nb, 8)].sum(axis=2)
        rows, cols = np.where(dists <= threshold)
        for r, c in zip(rows.tolist(), cols.tolist()):
            pairs.append((start + r, c, int(dists[r, c])))
    return pairs


def build_duplicate_components(
    sha256_list: list[str],
    decoded_sha256_list: list[str],
    phash_list: list[str],
    phash_threshold: int | None = None,
    precomputed_pairs: list[tuple[int, int, int]] | None = None,
) -> list[int]:
    """Group items using Union-Find over exact bytes, decoded pixels, and optional pHash."""
    n = len(sha256_list)
    uf = UnionFind(n)

    for key_list in (sha256_list, decoded_sha256_list):
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, k in enumerate(key_list):
            if k:
                buckets[k].append(idx)
        for idxs in buckets.values():
            if len(idxs) > 1:
                head = idxs[0]
                for other in idxs[1:]:
                    uf.union(head, other)

    if phash_threshold is not None:
        pairs = (
            [p for p in precomputed_pairs if p[2] <= phash_threshold]
            if precomputed_pairs is not None
            else find_near_dup_pairs(phash_list, phash_threshold)
        )
        for i, j, _ in pairs:
            uf.union(i, j)

    return uf.components()


def _summarize_clusters(
    df: pd.DataFrame,
    comp_ids: list[int],
    check_split: bool = False,
    check_patient: bool = False,
) -> dict[str, Any]:
    tmp = pd.DataFrame(
        {
            "comp": comp_ids,
            "label": df["label"].to_numpy(),
            "orig_split": df["orig_split"].to_numpy(),
            "patient_id": cast(pd.Series, df["patient_id"]).fillna("").to_numpy(),
        }
    )
    sizes = cast(pd.Series, tmp.groupby("comp").size())
    dup_comps = cast(pd.Series, sizes.loc[sizes > 1]).index
    dup_df = cast(pd.DataFrame, tmp.loc[cast(pd.Series, tmp["comp"]).isin(dup_comps)])

    label_nunique = cast(pd.Series, dup_df.groupby("comp")["label"].nunique()) if len(dup_df) else pd.Series(dtype=int)
    res: dict[str, Any] = {
        "n_images": int(len(df)),
        "n_unique_groups": int(sizes.shape[0]),
        "n_dup_clusters": int(len(dup_comps)),
        "n_images_in_dup_clusters": int(len(dup_df)),
        "n_redundant_images": int(len(dup_df) - len(dup_comps)),
        "max_cluster_size": int(sizes.max()) if len(sizes) else 0,
        "n_label_conflict_clusters": int((label_nunique > 1).sum()) if len(label_nunique) else 0,
    }

    if check_split:
        split_nunique = cast(pd.Series, dup_df.groupby("comp")["orig_split"].nunique()) if len(dup_df) else pd.Series(dtype=int)
        cross_comps = cast(pd.Series, split_nunique.loc[split_nunique > 1]).index
        cross_df = cast(pd.DataFrame, dup_df.loc[cast(pd.Series, dup_df["comp"]).isin(cross_comps)])
        n_test_total = int((tmp["orig_split"] == "Testing").sum())
        n_test_leaked = int((cross_df["orig_split"] == "Testing").sum())
        n_train_leaked = int((cross_df["orig_split"] == "Training").sum())
        res.update(
            {
                "n_cross_split_clusters": int(len(cross_comps)),
                "n_test_total": n_test_total,
                "n_test_with_train_twin": n_test_leaked,
                "pct_test_with_train_twin": round(100.0 * n_test_leaked / n_test_total, 2) if n_test_total else 0.0,
                "n_train_with_test_twin": n_train_leaked,
            }
        )

    if check_patient:
        pid_nunique = cast(pd.Series, dup_df.groupby("comp")["patient_id"].nunique()) if len(dup_df) else pd.Series(dtype=int)
        cross_pid = cast(pd.Series, pid_nunique.loc[pid_nunique > 1]).index
        res["n_cross_patient_dup_clusters"] = int(len(cross_pid))
        res["n_images_in_cross_patient_clusters"] = int(
            dup_df.loc[cast(pd.Series, dup_df["comp"]).isin(cross_pid)].shape[0]
        )

    return res


def _plot_eda_and_leakage(
    manifest_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    class_leak_df: pd.DataFrame,
    kag_df: pd.DataFrame,
    kag_pairs_max: list[tuple[int, int, int]],
    overlap_df: pd.DataFrame,
    primary_t: int,
    figures_dir: Path,
    root: Path,
) -> list[str]:
    ensure_dir(figures_dir)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    # 1. EDA: Class distribution across Figshare and Kaggle (Training vs Testing)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig_counts = cast(
        pd.Series,
        cast(pd.Series, manifest_df.loc[manifest_df["dataset"] == "figshare", "label"])
        .value_counts()
        .reindex(["glioma", "meningioma", "pituitary"]),
    )
    sns.barplot(
        x=fig_counts.index.tolist(),
        y=fig_counts.to_numpy(),
        ax=axes[0],
        palette="Blues_d",
        hue=fig_counts.index.tolist(),
        legend=False,
    )
    axes[0].set_title("Figshare Class Balance (3,064 slices, 233 patients)")
    axes[0].set_xlabel("Tumour Class")
    axes[0].set_ylabel("Slice Count")
    for p in axes[0].patches:
        rect = cast(Any, p)
        axes[0].annotate(
            f"{int(rect.get_height())}",
            (rect.get_x() + rect.get_width() / 2.0, rect.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    kag_sub = cast(pd.DataFrame, manifest_df.loc[manifest_df["dataset"] == "kaggle"])
    kag_counts = cast(pd.Series, kag_sub.groupby(["label", "orig_split"]).size()).reset_index(name="count")
    sns.barplot(
        data=kag_counts,
        x="label",
        y="count",
        hue="orig_split",
        order=["glioma", "meningioma", "notumor", "pituitary"],
        ax=axes[1],
        palette="Set2",
    )
    axes[1].set_title("Kaggle v2 Class Balance (7,200 images)")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Image Count")
    axes[1].legend(title="Official Split")
    for p in axes[1].patches:
        rect = cast(Any, p)
        if rect.get_height() > 0:
            axes[1].annotate(
                f"{int(rect.get_height())}",
                (rect.get_x() + rect.get_width() / 2.0, rect.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("Dataset Class Distributions — BrainScan AI (Research prototype)", fontsize=12, y=1.02)
    plt.tight_layout()
    p1 = figures_dir / "eda_class_distribution.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1.relative_to(root)))

    # 2. EDA: Kaggle image dimensions & border/pixel intensity by class (shortcut clues)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    kag_stats = cast(pd.DataFrame, stats_df.loc[stats_df["dataset"] == "kaggle"].copy())
    kag_stats["resolution"] = kag_stats["width"].astype(str) + "x" + kag_stats["height"].astype(str)
    top_res = cast(pd.Series, kag_stats["resolution"]).value_counts().head(8).index.tolist()
    res_plot = cast(pd.DataFrame, kag_stats.loc[cast(pd.Series, kag_stats["resolution"]).isin(top_res)])
    sns.countplot(data=res_plot, y="resolution", hue="label", order=top_res, ax=axes[0])
    axes[0].set_title("Kaggle Top Image Resolutions by Class")
    axes[0].set_xlabel("Count")
    axes[0].set_ylabel("Width x Height")
    axes[0].legend(fontsize=8)

    sns.boxplot(data=kag_stats, x="label", y="pixel_mean",
                order=["glioma", "meningioma", "notumor", "pituitary"], ax=axes[1])
    axes[1].set_title("Kaggle Mean Pixel Intensity by Class")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Mean Intensity (0-255)")

    sns.boxplot(data=kag_stats, x="label", y="border_mean",
                order=["glioma", "meningioma", "notumor", "pituitary"], ax=axes[2])
    axes[2].set_title("Kaggle Border Mean Intensity by Class")
    axes[2].set_xlabel("Class")
    axes[2].set_ylabel("Border Mean (0-255)")

    plt.tight_layout()
    p2 = figures_dir / "eda_image_dimensions_and_intensity.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2.relative_to(root)))

    # 3. E01: pHash threshold sweep (Kaggle redundant images & cross-split leakage %)
    phash_only = cast(
        pd.DataFrame,
        sweep_df.loc[
            (sweep_df["dataset"] == "kaggle") & (cast(pd.Series, sweep_df["method"]).str.startswith("phash_T"))
        ].copy(),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(phash_only["threshold"].to_numpy(), phash_only["n_images_in_dup_clusters"].to_numpy(), marker="o", label="Images in duplicate clusters")
    axes[0].plot(phash_only["threshold"].to_numpy(), phash_only["n_redundant_images"].to_numpy(), marker="s", label="Redundant images")
    axes[0].axvline(primary_t, color="crimson", linestyle="--", label=f"Primary T={primary_t}")
    axes[0].set_title("Kaggle Duplicate Cluster Sensitivity vs pHash Threshold")
    axes[0].set_xlabel("pHash Hamming Threshold T")
    axes[0].set_ylabel("Image Count")
    axes[0].legend()

    axes[1].plot(phash_only["threshold"].to_numpy(), phash_only["pct_test_with_train_twin"].to_numpy(), marker="o", color="darkorange", label="% Test leaked")
    axes[1].axvline(primary_t, color="crimson", linestyle="--", label=f"Primary T={primary_t}")
    for r in phash_only.to_dict(orient="records"):
        axes[1].annotate(
            f"{float(r['pct_test_with_train_twin']):.1f}%",
            (float(r["threshold"]), float(r["pct_test_with_train_twin"]) + 0.8),
            ha="center",
            fontsize=8,
        )
    axes[1].set_title("Kaggle Official Testing Images with Training Twin")
    axes[1].set_xlabel("pHash Hamming Threshold T")
    axes[1].set_ylabel("% of 1,600 Test Images")
    axes[1].legend()

    plt.tight_layout()
    p3 = figures_dir / "e01_phash_threshold_sweep.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3.relative_to(root)))

    # 4. E01: Kaggle Cross-Split Leakage by Class at primary_t
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cls_df = cast(pd.DataFrame, class_leak_df.loc[class_leak_df["label"] != "ALL"].copy())
    sns.barplot(data=cls_df, x="label", y="pct_test_leaked",
                order=["glioma", "meningioma", "notumor", "pituitary"], color="indianred", ax=ax)
    ax.set_title(f"Official Kaggle Cross-Split Leakage by Class (pHash <= {primary_t} + Exact)")
    ax.set_xlabel("Class")
    ax.set_ylabel("% of Official Test Set with Training Twin")
    cls_indexed = cls_df.set_index("label")
    for p, lbl_name in zip(ax.patches, ["glioma", "meningioma", "notumor", "pituitary"]):
        rect = cast(Any, p)
        row = cls_indexed.loc[lbl_name]
        ax.annotate(
            f"{int(cast(Any, row['n_test_leaked']))}/{int(cast(Any, row['n_test_total']))}\n({float(cast(Any, row['pct_test_leaked'])):.1f}%)",
            (rect.get_x() + rect.get_width() / 2.0, rect.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(float(cast(pd.Series, cls_df["pct_test_leaked"]).max()) * 1.25, 10.0))
    plt.tight_layout()
    p4 = figures_dir / "e01_kaggle_cross_split_leakage.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4.relative_to(root)))

    # 5. E01: Visual examples of direct cross-split Kaggle duplicates (d <= 2) & Kaggle-Figshare overlap
    example_rows: list[tuple[str, str, str]] = []
    seen_labels: set[str] = set()
    for i, j, d in sorted(kag_pairs_max, key=lambda x: x[2]):
        if d > 2:
            break
        ri, rj = kag_df.iloc[i], kag_df.iloc[j]
        lbl_i = str(ri["label"])
        if str(ri["orig_split"]) == str(rj["orig_split"]) or lbl_i != str(rj["label"]):
            continue
        if lbl_i in seen_labels:
            continue
        tr_row, te_row = (ri, rj) if str(ri["orig_split"]) == "Training" else (rj, ri)
        example_rows.append((str(tr_row["path"]), str(te_row["path"]), f"Kaggle Train/Test (d={d})\n{tr_row['label']}"))
        seen_labels.add(lbl_i)
        if len(example_rows) >= 2:
            break
    if not overlap_df.empty:
        ov_exact = overlap_df.sort_values("phash_hamming_dist").iloc[0]
        k_row = cast(pd.DataFrame, manifest_df.loc[manifest_df["image_id"] == ov_exact["kaggle_image_id"]]).iloc[0]
        f_row = cast(pd.DataFrame, manifest_df.loc[manifest_df["image_id"] == ov_exact["figshare_image_id"]]).iloc[0]
        example_rows.append(
            (
                str(k_row["path"]),
                str(f_row["path"]),
                f"Kaggle vs Figshare (d={ov_exact['phash_hamming_dist']})\n{k_row['label']} / {f_row['label']}",
            )
        )

    if example_rows:
        fig, axes = plt.subplots(len(example_rows), 2, figsize=(7, 3.2 * len(example_rows)))
        axes_grid = np.asarray(axes)
        if axes_grid.ndim == 1:
            axes_grid = axes_grid[None, :]
        for row_idx, (p_a, p_b, title) in enumerate(example_rows):
            for col_idx, rel_p in enumerate([p_a, p_b]):
                im_path = resolve_path(rel_p, root)
                with Image.open(im_path) as im:
                    arr = np.asarray(im)
                if arr.dtype == np.uint16:
                    p995 = float(np.percentile(arr.astype(np.float32), 99.5)) or 1.0
                    arr = np.clip(arr.astype(np.float32) / p995, 0, 1)
                axes_grid[row_idx, col_idx].imshow(arr, cmap="gray")
                axes_grid[row_idx, col_idx].set_xticks([])
                axes_grid[row_idx, col_idx].set_yticks([])
                axes_grid[row_idx, col_idx].set_xlabel(Path(rel_p).name, fontsize=8)
            axes_grid[row_idx, 0].set_ylabel(title, fontsize=9)
        fig.suptitle("Verified Duplicate & Cross-Dataset Overlap Examples", fontsize=11)
        plt.tight_layout()
        p5 = figures_dir / "e01_duplicate_examples.png"
        fig.savefig(p5, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p5.relative_to(root)))

    return saved


def run_audit(config_path: str | Path = "configs/audit.yaml") -> dict[str, Any]:
    """Execute Experiment E01 duplicate and leakage audit across Kaggle and Figshare."""
    cfg = load_config(config_path)
    root = get_project_root()

    manifest_path = resolve_path(cfg["audit"]["outputs"]["dataset_manifest"], root)
    details_path = resolve_path(cfg["audit"]["outputs"]["inventory_details"], root)
    stats_path = resolve_path(cfg["audit"]["outputs"]["image_stats"], root)
    card_path = resolve_path(cfg["audit"]["outputs"]["dataset_card"], root)

    manifest_df = pd.read_csv(manifest_path, dtype={"patient_id": str})
    details_df = pd.read_csv(details_path)
    stats_df = pd.read_csv(stats_path)
    dataset_card = read_json(card_path)

    merged = manifest_df.merge(
        cast(pd.DataFrame, details_df[["image_id", "decoded_sha256", "quality_flags"]]),
        on="image_id",
        how="left",
    )
    valid = cast(pd.DataFrame, merged.loc[~merged["is_corrupt"]].copy()).reset_index(drop=True)

    thresholds = [int(t) for t in cfg["audit"]["phash_thresholds"]]
    primary_t = int(cfg["audit"]["primary_phash_threshold"])
    max_t = max(thresholds)

    # ---- 1. Kaggle within-dataset audit ----
    kag_df = cast(pd.DataFrame, valid.loc[valid["dataset"] == "kaggle"].copy()).reset_index(drop=True)
    kag_pairs_max = find_near_dup_pairs(cast(pd.Series, kag_df["phash"]).tolist(), max_t)

    sweep_rows: list[dict[str, Any]] = []
    # Exact raw file SHA-256
    comp_sha = build_duplicate_components(
        cast(pd.Series, kag_df["sha256"]).tolist(), [""] * len(kag_df), cast(pd.Series, kag_df["phash"]).tolist(), phash_threshold=None
    )
    sweep_rows.append({"dataset": "kaggle", "method": "exact_file_sha256", "threshold": 0, **_summarize_clusters(kag_df, comp_sha, check_split=True)})

    # Exact decoded 256x256 SHA-256
    comp_dec = build_duplicate_components(
        cast(pd.Series, kag_df["sha256"]).tolist(), cast(pd.Series, kag_df["decoded_sha256"]).tolist(), cast(pd.Series, kag_df["phash"]).tolist(), phash_threshold=None
    )
    sweep_rows.append({"dataset": "kaggle", "method": "exact_file_or_decoded_sha256", "threshold": 0, **_summarize_clusters(kag_df, comp_dec, check_split=True)})

    primary_kag_comp: list[int] | None = None
    for t in thresholds:
        comp_t = build_duplicate_components(
            cast(pd.Series, kag_df["sha256"]).tolist(),
            cast(pd.Series, kag_df["decoded_sha256"]).tolist(),
            cast(pd.Series, kag_df["phash"]).tolist(),
            phash_threshold=t,
            precomputed_pairs=kag_pairs_max,
        )
        if t == primary_t:
            primary_kag_comp = comp_t
        sweep_rows.append({"dataset": "kaggle", "method": f"phash_T{t}_plus_exact", "threshold": t, **_summarize_clusters(kag_df, comp_t, check_split=True)})

    assert primary_kag_comp is not None
    # Remap component IDs deterministically in order of first appearance
    comp_remap: dict[int, str] = {}
    kag_group_ids: list[str] = []
    for c in primary_kag_comp:
        if c not in comp_remap:
            comp_remap[c] = f"kaggle_grp_{len(comp_remap):05d}"
        kag_group_ids.append(comp_remap[c])
    kag_df["group_id"] = kag_group_ids

    # Update group_id in dataset_manifest.csv
    gid_lookup = dict(zip(cast(pd.Series, kag_df["image_id"]).tolist(), cast(pd.Series, kag_df["group_id"]).tolist()))
    kag_id_mask = cast(pd.Series, manifest_df["image_id"]).isin(gid_lookup)
    manifest_df.loc[kag_id_mask, "group_id"] = cast(pd.Series, manifest_df.loc[kag_id_mask, "image_id"]).map(gid_lookup)
    manifest_df.to_csv(manifest_path, index=False)

    # Cross-split leakage by class at primary_t
    kag_split_nunique = cast(pd.Series, kag_df.groupby("group_id")["orig_split"].nunique())
    leaked_groups = set(cast(pd.Series, kag_split_nunique.loc[kag_split_nunique > 1]).index.tolist())
    kag_df["is_leaked_cross_split"] = cast(pd.Series, kag_df["group_id"]).isin(leaked_groups)

    class_leak_rows: list[dict[str, Any]] = []
    for lbl in sorted(cast(pd.Series, kag_df["label"]).unique().tolist()):
        sub_te = cast(pd.DataFrame, kag_df.loc[(kag_df["orig_split"] == "Testing") & (kag_df["label"] == lbl)])
        sub_tr = cast(pd.DataFrame, kag_df.loc[(kag_df["orig_split"] == "Training") & (kag_df["label"] == lbl)])
        n_te = len(sub_te)
        n_te_leak = int(cast(pd.Series, sub_te["is_leaked_cross_split"]).sum())
        n_tr_leak = int(cast(pd.Series, sub_tr["is_leaked_cross_split"]).sum())
        class_leak_rows.append(
            {
                "label": lbl,
                "n_test_total": n_te,
                "n_test_leaked": n_te_leak,
                "pct_test_leaked": round(100.0 * n_te_leak / n_te, 2) if n_te else 0.0,
                "n_train_total": len(sub_tr),
                "n_train_leaked": n_tr_leak,
            }
        )
    all_te = cast(pd.DataFrame, kag_df.loc[kag_df["orig_split"] == "Testing"])
    all_tr = cast(pd.DataFrame, kag_df.loc[kag_df["orig_split"] == "Training"])
    all_te_leaked = int(cast(pd.Series, all_te["is_leaked_cross_split"]).sum())
    class_leak_rows.append(
        {
            "label": "ALL",
            "n_test_total": len(all_te),
            "n_test_leaked": all_te_leaked,
            "pct_test_leaked": round(100.0 * all_te_leaked / len(all_te), 2),
            "n_train_total": len(all_tr),
            "n_train_leaked": int(cast(pd.Series, all_tr["is_leaked_cross_split"]).sum()),
        }
    )
    class_leak_df = pd.DataFrame(class_leak_rows)

    # ---- 2. Figshare within-dataset audit ----
    fig_df = cast(pd.DataFrame, valid.loc[valid["dataset"] == "figshare"].copy()).reset_index(drop=True)
    fig_pairs_max = find_near_dup_pairs(cast(pd.Series, fig_df["phash"]).tolist(), max_t)
    fig_comp_exact = build_duplicate_components(
        cast(pd.Series, fig_df["sha256"]).tolist(), cast(pd.Series, fig_df["decoded_sha256"]).tolist(), cast(pd.Series, fig_df["phash"]).tolist(), phash_threshold=None
    )
    fig_sweep_rows = [
        {"dataset": "figshare", "method": "exact_file_or_decoded_sha256", "threshold": 0, **_summarize_clusters(fig_df, fig_comp_exact, check_patient=True)}
    ]
    for t in thresholds:
        comp_t = build_duplicate_components(
            cast(pd.Series, fig_df["sha256"]).tolist(),
            cast(pd.Series, fig_df["decoded_sha256"]).tolist(),
            cast(pd.Series, fig_df["phash"]).tolist(),
            phash_threshold=t,
            precomputed_pairs=fig_pairs_max,
        )
        fig_sweep_rows.append({"dataset": "figshare", "method": f"phash_T{t}_plus_exact", "threshold": t, **_summarize_clusters(fig_df, comp_t, check_patient=True)})

    sweep_df = pd.DataFrame(sweep_rows + fig_sweep_rows)

    # ---- 3. Cross-dataset overlap: Kaggle vs Figshare ----
    fig_dec_map: dict[str, list[int]] = defaultdict(list)
    for idx, dec in enumerate(cast(pd.Series, fig_df["decoded_sha256"]).tolist()):
        if dec:
            fig_dec_map[dec].append(idx)

    cross_pairs_max = find_cross_near_dup_pairs(
        cast(pd.Series, kag_df["phash"]).tolist(),
        cast(pd.Series, fig_df["phash"]).tolist(),
        max_t,
    )
    cross_dist_map: dict[tuple[int, int], int] = {(ki, fi): d for ki, fi, d in cross_pairs_max}

    # Add exact decoded matches if any exceeded max_t (defensive)
    for ki, dec in enumerate(cast(pd.Series, kag_df["decoded_sha256"]).tolist()):
        for fi in fig_dec_map.get(dec, []):
            if (ki, fi) not in cross_dist_map:
                # Compute exact pHash distance
                d = int(bin(int(str(kag_df.loc[ki, "phash"]), 16) ^ int(str(fig_df.loc[fi, "phash"]), 16)).count("1"))
                cross_dist_map[(ki, fi)] = d

    cross_summary_rows: list[dict[str, Any]] = []
    exact_pairs = [
        (ki, fi)
        for ki, dec in enumerate(cast(pd.Series, kag_df["decoded_sha256"]).tolist())
        for fi in fig_dec_map.get(dec, [])
    ]
    cross_summary_rows.append(
        {
            "method": "exact_decoded_sha256",
            "threshold": 0,
            "n_matching_pairs": len(exact_pairs),
            "n_unique_kaggle_images": len({ki for ki, _ in exact_pairs}),
            "n_unique_figshare_images": len({fi for _, fi in exact_pairs}),
        }
    )
    for t in thresholds:
        t_pairs = [(ki, fi) for (ki, fi), d in cross_dist_map.items() if d <= t]
        cross_summary_rows.append(
            {
                "method": f"phash_T{t}_plus_exact",
                "threshold": t,
                "n_matching_pairs": len(t_pairs),
                "n_unique_kaggle_images": len({ki for ki, _ in t_pairs}),
                "n_unique_figshare_images": len({fi for _, fi in t_pairs}),
            }
        )
    cross_summary_df = pd.DataFrame(cross_summary_rows)

    overlap_rows: list[dict[str, Any]] = []
    for (ki, fi), d in sorted(cross_dist_map.items(), key=lambda x: (x[1], x[0][0], x[0][1])):
        kr = kag_df.iloc[ki]
        fr = fig_df.iloc[fi]
        exact_dec = kr["decoded_sha256"] == fr["decoded_sha256"]
        if d <= primary_t or exact_dec:
            overlap_rows.append(
                {
                    "kaggle_image_id": kr["image_id"],
                    "kaggle_label": kr["label"],
                    "kaggle_orig_split": kr["orig_split"],
                    "kaggle_group_id": kr["group_id"],
                    "figshare_image_id": fr["image_id"],
                    "figshare_label": fr["label"],
                    "figshare_patient_id": fr["patient_id"],
                    "exact_decoded_match": bool(exact_dec),
                    "phash_hamming_dist": int(d),
                    "label_match": bool(kr["label"] == fr["label"]),
                }
            )
    overlap_df = pd.DataFrame(overlap_rows)

    # ---- 4. Build duplicate_groups.csv and label_conflicts.csv ----
    dup_group_rows: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []

    for gid, grp in kag_df.groupby("group_id"):
        if len(grp) < 2:
            continue
        labels = sorted(cast(pd.Series, grp["label"]).unique().tolist())
        splits = sorted(cast(pd.Series, grp["orig_split"]).unique().tolist())
        has_conflict = len(labels) > 1
        dup_group_rows.append(
            {
                "dataset": "kaggle",
                "group_id": gid,
                "size": int(len(grp)),
                "labels": "|".join(labels),
                "n_distinct_labels": int(len(labels)),
                "has_label_conflict": bool(has_conflict),
                "orig_splits": "|".join(splits),
                "spans_train_test": bool(len(splits) > 1),
                "image_ids": "|".join(cast(pd.Series, grp["image_id"]).tolist()),
            }
        )
        if has_conflict:
            conflict_rows.append(
                {
                    "scope": "kaggle_within",
                    "group_id": gid,
                    "size": int(len(grp)),
                    "labels": "|".join(labels),
                    "image_ids": "|".join(cast(pd.Series, grp["image_id"]).tolist()),
                }
            )

    # Figshare exact/near-duplicate clusters at primary_t
    fig_comp_primary = build_duplicate_components(
        cast(pd.Series, fig_df["sha256"]).tolist(),
        cast(pd.Series, fig_df["decoded_sha256"]).tolist(),
        cast(pd.Series, fig_df["phash"]).tolist(),
        phash_threshold=primary_t,
        precomputed_pairs=fig_pairs_max,
    )
    fig_df["dup_cluster"] = [f"fig_dup_{c:05d}" for c in fig_comp_primary]
    for cid, grp in fig_df.groupby("dup_cluster"):
        if len(grp) < 2:
            continue
        labels = sorted(cast(pd.Series, grp["label"]).unique().tolist())
        pids = sorted(cast(pd.Series, grp["patient_id"]).unique().tolist())
        has_conflict = len(labels) > 1
        dup_group_rows.append(
            {
                "dataset": "figshare",
                "group_id": cid,
                "size": int(len(grp)),
                "labels": "|".join(labels),
                "n_distinct_labels": int(len(labels)),
                "has_label_conflict": bool(has_conflict),
                "orig_splits": f"{len(pids)}_patients",
                "spans_train_test": False,
                "image_ids": "|".join(cast(pd.Series, grp["image_id"]).tolist()),
            }
        )
        if has_conflict:
            conflict_rows.append(
                {
                    "scope": "figshare_within",
                    "group_id": cid,
                    "size": int(len(grp)),
                    "labels": "|".join(labels),
                    "image_ids": "|".join(cast(pd.Series, grp["image_id"]).tolist()),
                }
            )

    if not overlap_df.empty:
        ov_conf = cast(pd.DataFrame, overlap_df.loc[~cast(pd.Series, overlap_df["label_match"])])
        for _, r in ov_conf.iterrows():
            conflict_rows.append(
                {
                    "scope": "kaggle_vs_figshare",
                    "group_id": r["kaggle_group_id"],
                    "size": 2,
                    "labels": f"{r['kaggle_label']}|{r['figshare_label']}",
                    "image_ids": f"{r['kaggle_image_id']}|{r['figshare_image_id']}",
                }
            )

    dup_groups_df = pd.DataFrame(dup_group_rows)
    conflicts_df = pd.DataFrame(
        conflict_rows,
        columns=pd.Index(["scope", "group_id", "size", "labels", "image_ids"]),
    )

    # ---- 5. Save tables and JSON summary ----
    dup_out = resolve_path(cfg["audit"]["outputs"]["duplicate_groups"], root)
    overlap_out = resolve_path(cfg["audit"]["outputs"]["overlap_kaggle_figshare"], root)
    conflict_out = resolve_path(cfg["audit"]["outputs"]["label_conflicts"], root)
    sweep_out = resolve_path(cfg["audit"]["outputs"]["phash_sweep_table"], root)
    cls_leak_out = resolve_path(cfg["audit"]["outputs"]["kaggle_cross_split_table"], root)
    cross_out = resolve_path(cfg["audit"]["outputs"]["cross_dataset_table"], root)
    summary_out = resolve_path(cfg["audit"]["outputs"]["dataset_summary_json"], root)
    report_out = resolve_path(cfg["audit"]["outputs"]["leakage_report"], root)
    figures_dir = resolve_path(cfg["audit"]["outputs"]["figures_dir"], root)

    for p in [dup_out, overlap_out, conflict_out, sweep_out, cls_leak_out, cross_out, summary_out, report_out]:
        ensure_dir(p.parent)

    dup_groups_df.to_csv(dup_out, index=False)
    overlap_df.to_csv(overlap_out, index=False)
    conflicts_df.to_csv(conflict_out, index=False)
    sweep_df.to_csv(sweep_out, index=False)
    class_leak_df.to_csv(cls_leak_out, index=False)
    cross_summary_df.to_csv(cross_out, index=False)

    saved_figs = _plot_eda_and_leakage(
        manifest_df=manifest_df,
        stats_df=stats_df,
        sweep_df=sweep_df,
        class_leak_df=class_leak_df,
        kag_df=kag_df,
        kag_pairs_max=kag_pairs_max,
        overlap_df=overlap_df,
        primary_t=primary_t,
        figures_dir=figures_dir,
        root=root,
    )

    kag_primary_row = cast(pd.DataFrame, sweep_df.loc[(sweep_df["dataset"] == "kaggle") & (sweep_df["threshold"] == primary_t)]).iloc[0].to_dict()
    kag_t6_row = cast(pd.DataFrame, sweep_df.loc[(sweep_df["dataset"] == "kaggle") & (sweep_df["threshold"] == 6)]).iloc[0].to_dict()
    kag_exact_row = cast(pd.DataFrame, sweep_df.loc[(sweep_df["dataset"] == "kaggle") & (sweep_df["method"] == "exact_file_or_decoded_sha256")]).iloc[0].to_dict()
    fig_primary_row = cast(pd.DataFrame, sweep_df.loc[(sweep_df["dataset"] == "figshare") & (sweep_df["threshold"] == primary_t)]).iloc[0].to_dict()
    cross_primary_row = cast(pd.DataFrame, cross_summary_df.loc[cross_summary_df["threshold"] == primary_t]).iloc[0].to_dict()

    dataset_summary = {
        "disclaimer": cfg["project"]["disclaimer"],
        "dataset_card": dataset_card,
        "leakage_audit_e01": {
            "primary_phash_threshold": primary_t,
            "kaggle_exact": kag_exact_row,
            "kaggle_primary": kag_primary_row,
            "kaggle_T6": kag_t6_row,
            "kaggle_cross_split_by_class": class_leak_df.to_dict(orient="records"),
            "figshare_primary": fig_primary_row,
            "cross_dataset_overlap_primary": cross_primary_row,
            "n_label_conflicts": int(len(conflicts_df)),
        },
        "figures": saved_figs,
    }
    write_json(dataset_summary, summary_out)

    # ---- 6. Write leakage_report.md strictly from computed numbers ----
    env = get_env_metadata()
    md_lines = [
        "# Experiment E01 — Duplicate & Leakage Audit Report",
        "",
        "> **Research prototype — not for clinical use.** All figures below were computed directly from the downloaded datasets via `src/data/inventory.py` and `src/data/deduplication.py`.",
        "",
        f"- **Python / Environment:** Python `{env['python_version']}`, NumPy `{env['numpy_version']}`, git `{env['git_commit']}`",
        f"- **Primary Near-Duplicate Criterion:** Exact file SHA-256 OR exact decoded 256×256 grayscale SHA-256 OR 64-bit pHash Hamming distance ≤ `{primary_t}` (union-find connected components; selected after sweeping `T ∈ {{2, 4, 6, 8, 10}}` because `T=6` causes transitive chaining up to cluster size {int(kag_t6_row['max_cluster_size'])} with {int(kag_t6_row['n_label_conflict_clusters'])} label conflicts).",
        "",
        "## 1. Verified Dataset Counts & Quality Audit",
        "",
        f"- **Figshare (Cheng):** `{dataset_card['figshare']['total_images']}` slices across `{dataset_card['figshare']['unique_patients']}` unique patients (`meningioma={dataset_card['figshare']['class_counts'].get('meningioma', 0)}`, `glioma={dataset_card['figshare']['class_counts'].get('glioma', 0)}`, `pituitary={dataset_card['figshare']['class_counts'].get('pituitary', 0)}`). Corrupt: `{dataset_card['figshare']['corrupt_count']}`. Quality flags: `{dataset_card['figshare']['quality_flag_counts']}`.",
        f"- **Kaggle Brain Tumor MRI (Nickparvar v2):** `{dataset_card['kaggle']['total_images']}` images (`Training={dataset_card['kaggle']['split_counts'].get('Training', 0)}`, `Testing={dataset_card['kaggle']['split_counts'].get('Testing', 0)}`). Corrupt: `{dataset_card['kaggle']['corrupt_count']}`. Unique dimensions: `{dataset_card['kaggle']['unique_dimensions_count']}`. Quality flags: `{dataset_card['kaggle']['quality_flag_counts']}`.",
        "",
        "## 2. Kaggle Official Split Cross-Leakage & pHash Sensitivity Sweep",
        "",
        f"At primary threshold **T = {primary_t}**, Kaggle contains **{int(kag_primary_row['n_dup_clusters'])}** duplicate clusters covering **{int(kag_primary_row['n_images_in_dup_clusters'])}** images (**{int(kag_primary_row['n_redundant_images'])}** redundant images; **{int(kag_primary_row['n_unique_groups'])}** unique groups from 7,200 images; max cluster size **{int(kag_primary_row['max_cluster_size'])}**).",
        f"Crucially, **{int(kag_primary_row['n_cross_split_clusters'])}** duplicate clusters span the official `Training` and `Testing` folders: **{int(kag_primary_row['n_test_with_train_twin'])} / {int(kag_primary_row['n_test_total'])} ({kag_primary_row['pct_test_with_train_twin']:.2f}%)** of official `Testing` images have at least one duplicate or near-duplicate twin in `Training`.",
        "",
        "### pHash Threshold Sensitivity (Kaggle & Figshare)",
        "",
        "| Dataset | Method | Threshold | Unique Groups | Dup Clusters | Images in Clusters | Redundant Images | Cross-Split Clusters | Test w/ Train Twin (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweep_df.to_dict(orient="records"):
        cs = int(r["n_cross_split_clusters"]) if bool(pd.notna(r.get("n_cross_split_clusters"))) else "-"
        pct_s = f"{int(r['n_test_with_train_twin'])} ({float(r['pct_test_with_train_twin']):.2f}%)" if bool(pd.notna(r.get("pct_test_with_train_twin"))) else "-"
        md_lines.append(
            f"| {r['dataset']} | {r['method']} | {int(r['threshold'])} | {int(r['n_unique_groups'])} | {int(r['n_dup_clusters'])} | {int(r['n_images_in_dup_clusters'])} | {int(r['n_redundant_images'])} | {cs} | {pct_s} |"
        )

    md_lines.extend(
        [
            "",
            f"### Official Kaggle Cross-Split Leakage by Class (T = {primary_t})",
            "",
            "| Class | Testing Total | Testing w/ Training Twin | % Leaked | Training w/ Testing Twin |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in class_leak_df.to_dict(orient="records"):
        md_lines.append(
            f"| {r['label']} | {int(r['n_test_total'])} | {int(r['n_test_leaked'])} | {float(r['pct_test_leaked']):.2f}% | {int(r['n_train_leaked'])} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Cross-Dataset Overlap (Kaggle v2 vs Figshare)",
            "",
            f"At **T = {primary_t}** (plus exact decoded hash), **{cross_primary_row['n_unique_kaggle_images']}** unique Kaggle images match **{cross_primary_row['n_unique_figshare_images']}** unique Figshare slices (**{cross_primary_row['n_matching_pairs']}** pairs total). Therefore, Kaggle and Figshare are **not independent**.",
            "",
            "| Method | Threshold | Matching Pairs | Unique Kaggle Images | Unique Figshare Slices |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in cross_summary_df.to_dict(orient="records"):
        md_lines.append(
            f"| {r['method']} | {int(r['threshold'])} | {int(r['n_matching_pairs'])} | {int(r['n_unique_kaggle_images'])} | {int(r['n_unique_figshare_images'])} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Figshare Within-Dataset Clusters & Label Conflicts",
            "",
            f"- **Figshare within-dataset duplicates at T = {primary_t}:** `{int(fig_primary_row['n_dup_clusters'])}` clusters (`{int(fig_primary_row['n_images_in_dup_clusters'])}` slices), of which `{int(fig_primary_row['n_cross_patient_dup_clusters'])}` clusters (`{int(fig_primary_row['n_images_in_cross_patient_clusters'])}` slices) span multiple `patient_id`s (adjacent/similar anatomical slices across patients — Figshare splits remain grouped by `patient_id`).",
            f"- **Label conflicts detected (across Kaggle within, Figshare within, and Kaggle-vs-Figshare at T = {primary_t}):** `{len(conflicts_df)}` entries (saved to `data/manifests/label_conflicts.csv`).",
            "",
            "## 5. Limitations & Notes",
            "",
            "- Deduplicating Kaggle removes detectable exact/near-duplicate leakage, **not** unknown patient-level overlap (Kaggle has no patient IDs).",
            "- Generated figures: " + ", ".join(f"`{f}`" for f in saved_figs),
        ]
    )

    report_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"E01 Audit complete -> {report_out}")
    print(
        f"Kaggle T={primary_t}: {int(kag_primary_row['n_unique_groups'])} groups, "
        f"{int(kag_primary_row['n_test_with_train_twin'])}/{int(kag_primary_row['n_test_total'])} "
        f"({kag_primary_row['pct_test_with_train_twin']:.2f}%) official test images leaked"
    )
    print(
        f"Kaggle-vs-Figshare T={primary_t}: {int(cross_primary_row['n_unique_kaggle_images'])} Kaggle images "
        f"<-> {int(cross_primary_row['n_unique_figshare_images'])} Figshare slices"
    )
    print(f"Label conflicts at T={primary_t}: {len(conflicts_df)}")
    return dataset_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run duplicate and leakage audit (Experiment E01).")
    parser.add_argument("--config", default="configs/audit.yaml", help="Path to audit config YAML.")
    args = parser.parse_args()
    run_audit(args.config)


if __name__ == "__main__":
    main()
