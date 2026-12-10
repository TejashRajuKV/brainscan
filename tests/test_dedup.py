"""Unit tests for deduplication, Union-Find, Hamming distance, and leakage detection."""

from __future__ import annotations

import hashlib

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src.data.deduplication import (
    UnionFind,
    _summarize_clusters,
    build_duplicate_components,
    find_cross_near_dup_pairs,
    find_near_dup_pairs,
)


def test_union_find_connectivity() -> None:
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(3, 4)
    comps = uf.components()
    assert comps[0] == comps[1] == comps[2]
    assert comps[3] == comps[4]
    assert comps[0] != comps[3]


def test_vectorized_hamming_matches_imagehash() -> None:
    rng = np.random.default_rng(42)
    imgs = [
        Image.fromarray(rng.integers(0, 256, size=(64, 64), dtype=np.uint8), mode="L")
        for _ in range(6)
    ]
    # Make index 1 a slightly perturbed copy of index 0
    arr0 = np.asarray(imgs[0], dtype=np.int16)
    arr1 = np.clip(arr0 + 2, 0, 255).astype(np.uint8)
    imgs[1] = Image.fromarray(arr1, mode="L")

    ih_objs = [imagehash.phash(im) for im in imgs]
    hexes = [str(h) for h in ih_objs]

    pairs = find_near_dup_pairs(hexes, threshold=64)
    pair_dict = {(i, j): d for i, j, d in pairs}
    for i in range(len(ih_objs)):
        for j in range(i + 1, len(ih_objs)):
            expected = int(ih_objs[i] - ih_objs[j])
            assert pair_dict[(i, j)] == expected

    # Cross-dataset comparison
    cross_pairs = find_cross_near_dup_pairs(hexes[:2], hexes[2:], threshold=64)
    cross_dict = {(i, j): d for i, j, d in cross_pairs}
    for i in range(2):
        for j in range(4):
            assert cross_dict[(i, j)] == int(ih_objs[i] - ih_objs[j + 2])


def test_build_duplicate_components_combines_exact_decoded_and_phash() -> None:
    # 0 and 1 share raw sha; 1 and 2 share decoded sha; 3 and 4 are pHash close; 5 is singleton
    h_base = "0000000000000000"
    h_near = "000000000000000f"  # Hamming distance 4 from h_base
    h_far = "ffffffffffffffff"   # Hamming distance 64

    comps = build_duplicate_components(
        sha256_list=["a", "a", "b", "c", "d", "e"],
        decoded_sha256_list=["x", "y", "y", "z1", "z2", "z3"],
        phash_list=[h_far, h_far, h_far, h_base, h_near, "f0f0f0f0f0f0f0f0"],
        phash_threshold=6,
    )
    assert comps[0] == comps[1] == comps[2]
    assert comps[3] == comps[4]
    assert comps[5] not in (comps[0], comps[3])


def test_cross_split_leakage_and_label_conflict_summary() -> None:
    df = pd.DataFrame(
        {
            "label": ["glioma", "glioma", "meningioma", "pituitary", "glioma"],
            "orig_split": ["Training", "Testing", "Training", "Testing", "Testing"],
            "patient_id": ["p1", "p1", "p2", "p3", "p4"],
        }
    )
    # Cluster 0: (0, 1) -> Training + Testing, same label
    # Cluster 2: (2, 3) -> Training + Testing, label conflict
    # Singleton 4: Testing only
    comps = [0, 0, 2, 2, 4]
    summary = _summarize_clusters(df, comps, check_split=True)
    assert summary["n_dup_clusters"] == 2
    assert summary["n_cross_split_clusters"] == 2
    assert summary["n_test_total"] == 3
    assert summary["n_test_with_train_twin"] == 2
    assert summary["n_label_conflict_clusters"] == 1


def test_decoded_sha256_invariant_to_recompression(tmp_path) -> None:
    arr = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    p_png = tmp_path / "img.png"
    p_bmp = tmp_path / "img.bmp"
    Image.fromarray(arr, mode="L").save(p_png)
    Image.fromarray(arr, mode="L").save(p_bmp)

    assert hashlib.sha256(p_png.read_bytes()).hexdigest() != hashlib.sha256(p_bmp.read_bytes()).hexdigest()
    dec1 = hashlib.sha256(np.asarray(Image.open(p_png).convert("L")).tobytes()).hexdigest()
    dec2 = hashlib.sha256(np.asarray(Image.open(p_bmp).convert("L")).tobytes()).hexdigest()
    assert dec1 == dec2
