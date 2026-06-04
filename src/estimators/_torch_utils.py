"""Shared utilities for torch-based estimators."""

from __future__ import annotations

import numpy as np
import torch


def to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert a torch tensor to a numpy array without using the torch-numpy bridge.

    This avoids compatibility issues between torch 2.2 and numpy 2.x
    by going through Python lists.
    """
    return np.array(t.detach().tolist(), dtype=np.float64)


def to_torch(a: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert a numpy array to a torch tensor without using the torch-numpy bridge."""
    return torch.tensor(a.tolist(), dtype=dtype)
