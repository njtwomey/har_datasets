from __future__ import annotations

import numpy as np
import pytest

FS = 50.0


@pytest.fixture
def noise():
    """Gaussian noise windows (20, 4, 128)."""
    return np.random.default_rng(0).standard_normal((20, 4, 128))


@pytest.fixture
def sines():
    """2 Hz sinusoids with random amplitude plus noise, (10, 6, 128) float32 at 50 Hz."""
    rng = np.random.default_rng(0)
    t = np.arange(128) / FS
    base = np.sin(2 * np.pi * 2.0 * t)
    return (base[None, None, :] * rng.uniform(0.5, 2, (10, 6, 1)) + 0.1 * rng.normal(size=(10, 6, 128))).astype(
        np.float32
    )
