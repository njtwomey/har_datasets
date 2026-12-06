"""Deep learning with PyTorch Lightning (requires the ``torch`` extra).

* :mod:`~har_datasets.models.deep.architectures`: FCN, ResNet1D, DeepConvLSTM (``nn.Module``)
* :mod:`~har_datasets.models.deep.data`: ``WindowDataset`` and the ``HARDataModule`` (subject-wise validation)
* :mod:`~har_datasets.models.deep.module`: ``HARClassifierModule``, the ``LightningModule``
* :mod:`~har_datasets.models.deep.estimator`: ``TorchClassifier``, a scikit-learn adapter around the above

Without PyTorch and Lightning, importing this package raises an ``ImportError`` that names the extra to install.
"""

try:
    import lightning  # noqa: F401
    import torch  # noqa: F401
except ImportError as e:  # pragma: no cover - depends on the environment (tested by hiding torch)
    raise ImportError(
        "har_datasets.models.deep needs PyTorch and Lightning, the 'torch' extra: "
        "pip install 'har-datasets[torch]' (or uv sync --extra torch)"
    ) from e

from har_datasets.models.deep.architectures import ARCHITECTURES, FCN, DeepConvLSTM, ResNet1D
from har_datasets.models.deep.data import HARDataModule, Standardiser, WindowDataset
from har_datasets.models.deep.estimator import TorchClassifier, default_accelerator
from har_datasets.models.deep.module import HARClassifierModule

__all__ = [
    "ARCHITECTURES",
    "FCN",
    "DeepConvLSTM",
    "HARClassifierModule",
    "HARDataModule",
    "ResNet1D",
    "Standardiser",
    "TorchClassifier",
    "WindowDataset",
    "default_accelerator",
]
