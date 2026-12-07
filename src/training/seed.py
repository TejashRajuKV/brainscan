import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed the default Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
