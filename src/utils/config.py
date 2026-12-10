"""YAML configuration loader and environment metadata utilities."""

from __future__ import annotations

import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def get_project_root() -> Path:
    """Return the Brain_Scan repository root directory."""
    return Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config, recursively merging any referenced `base_config`."""
    root = get_project_root()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict) or not all(isinstance(key, str) for key in cfg):
        raise ValueError(f"{cfg_path} must contain a YAML mapping with string keys")

    base_ref = cfg.get("base_config")
    if base_ref:
        base_cfg = load_config(base_ref)
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def resolve_path(rel_or_abs: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (root or get_project_root()) / p


def get_env_metadata() -> dict[str, Any]:
    """Record Python, PyTorch, NumPy, device, and git commit (if available)."""
    git_commit = "unknown"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=get_project_root(),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            git_commit = res.stdout.strip()
    except OSError:
        pass

    torch_version_info = getattr(torch, "version", None)
    cuda_version = getattr(torch_version_info, "cuda", None)
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": cuda_version,
        "mps_available": bool(torch.backends.mps.is_available()),
        "git_commit": git_commit,
    }
