"""Deterministic random seed control across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random

from configs.constants import SEED_DEFAULT


def set_seed(seed: int = SEED_DEFAULT) -> int:
    """Fix random seeds for reproducible training and evaluation across machines."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
