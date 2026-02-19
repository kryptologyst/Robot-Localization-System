"""Device management utilities for CUDA/MPS/CPU fallback."""

import logging
from typing import Literal

import torch

logger = logging.getLogger(__name__)

DeviceType = Literal["cuda", "mps", "cpu"]


def get_device(preferred_device: DeviceType = "cuda") -> torch.device:
    """Get the best available device with fallback.
    
    Args:
        preferred_device: Preferred device type
        
    Returns:
        Available torch device
    """
    if preferred_device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif preferred_device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device (Apple Silicon)")
    elif preferred_device == "cpu":
        device = torch.device("cpu")
        logger.info("Using CPU device")
    else:
        # Fallback logic
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Fallback to CUDA device: {torch.cuda.get_device_name()}")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Fallback to MPS device (Apple Silicon)")
        else:
            device = torch.device("cpu")
            logger.info("Fallback to CPU device")
    
    return device


def get_numpy_device() -> str:
    """Get device string for NumPy operations (for compatibility).
    
    Returns:
        Device string ("cpu" for NumPy)
    """
    return "cpu"
