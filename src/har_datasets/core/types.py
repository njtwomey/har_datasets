"""Shared type aliases (PEP 695)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
"""float64 array of any shape."""

type Float32Array = NDArray[np.float32]
"""float32 array of any shape (the storage dtype for sensor data)."""

type IntArray = NDArray[np.intp]
"""Index array."""

type CodeArray = NDArray[np.int16]
"""Integer label codes; -1 marks unlabelled samples."""

type StrArray = NDArray[np.str_]
"""Array of strings (labels, subject ids)."""

type Split = tuple[IntArray, IntArray]
"""A ``(train_indices, test_indices)`` pair."""
