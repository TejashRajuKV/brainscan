from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read one YAML configuration with string keys at the top level."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError(f"{config_path} must contain a YAML mapping with string keys")

    return config
