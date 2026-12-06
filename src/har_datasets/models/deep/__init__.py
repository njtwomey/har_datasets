"""Deep learning with PyTorch Lightning (requires the ``torch`` extra).

* :mod:`~har_datasets.models.deep.architectures`: FCN, ResNet1D, DeepConvLSTM (``nn.Module``)
* :mod:`~har_datasets.models.deep.data`: ``WindowDataset`` and the ``HARDataModule`` (subject-wise validation)
* :mod:`~har_datasets.models.deep.module`: ``HARClassifierModule``, the ``LightningModule``
* :mod:`~har_datasets.models.deep.estimator`: ``TorchClassifier``, a scikit-learn adapter around the above
* :mod:`~har_datasets.models.deep.autoencoder`: ``ConvAutoencoderFeatures``, a learned feature extractor
"""

from har_datasets.models.deep.architectures import ARCHITECTURES, FCN, DeepConvLSTM, ResNet1D
from har_datasets.models.deep.autoencoder import ConvAutoencoder, ConvAutoencoderFeatures
from har_datasets.models.deep.data import HARDataModule, Standardiser, WindowDataset
from har_datasets.models.deep.estimator import TorchClassifier, default_accelerator
from har_datasets.models.deep.module import HARClassifierModule

__all__ = [
    "ARCHITECTURES",
    "FCN",
    "ConvAutoencoder",
    "ConvAutoencoderFeatures",
    "DeepConvLSTM",
    "HARClassifierModule",
    "HARDataModule",
    "ResNet1D",
    "Standardiser",
    "TorchClassifier",
    "WindowDataset",
    "default_accelerator",
]
