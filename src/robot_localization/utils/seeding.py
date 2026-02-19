"""Utility functions for deterministic seeding across different frameworks."""

import random
from typing import Optional

import numpy as np
import torch


def set_deterministic_seed(seed: int) -> None:
    """Set deterministic seed for all random number generators.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    torch.manual_seed(seed)
    
    # For reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
