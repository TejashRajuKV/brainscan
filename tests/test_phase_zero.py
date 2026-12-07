import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.training.seed import seed_everything
from src.utils.config import load_config


def test_project_seed_reproduces_random_values() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    seed = load_config(config_path)["seed"]

    seed_everything(seed)
    python_values = random.random()
    numpy_values = np.random.rand(8)
    tensor = torch.rand(8)

    seed_everything(seed)
    assert random.random() == python_values
    np.testing.assert_array_equal(np.random.rand(8), numpy_values)
    assert torch.equal(torch.rand(8), tensor)


@pytest.mark.parametrize("contents", ["", "- one\n- two\n", "42: value\n"])
def test_load_config_requires_a_mapping_with_string_keys(tmp_path: Path, contents: str) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping with string keys"):
        load_config(config_path)
