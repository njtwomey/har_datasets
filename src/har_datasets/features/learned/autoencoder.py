"""A 1D convolutional autoencoder as a learned feature extractor (scikit-learn transformer).

The encoder compresses each standardised window to a short code; :meth:`ConvAutoencoderFeatures.transform`
returns that code. Training is unsupervised (reconstruction error), so the code describes movement, not
labels. Fit it per outer fold with :func:`har_datasets.fit_features`.

PyTorch (the ``torch`` extra) is imported when the extractor is first fitted or applied, so it can be imported,
configured and described (in a feature spec or experiment record) without it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Tags
from sklearn.utils.validation import check_is_fitted

from har_datasets.core.types import FloatArray, StrArray
from har_datasets.features.base import check_windows
from har_datasets.logging import logger

if TYPE_CHECKING:
    import torch

    from har_datasets.features.learned.autoencoder_network import ConvAutoencoder


def _require_torch() -> None:
    """Check that PyTorch can be imported.

    Raises:
        ImportError: Naming the extra to install.
    """
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "ConvAutoencoderFeatures needs PyTorch and Lightning, the 'torch' extra: "
            "pip install 'har-datasets[torch]' (or uv sync --extra torch)"
        ) from e


class ConvAutoencoderFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """The code of a 1D convolutional autoencoder trained to reconstruct the (standardised) training windows.

    Args:
        code: Code size (number of output features).
        width: Channels of the first conv block (later blocks have twice as many).
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Peak learning rate (AdamW, one-cycle schedule).
        weight_decay: AdamW weight decay.
        device: Lightning accelerator for training (``"cpu"``, ``"mps"``, ``"cuda"``; default: cuda, mps or cpu,
            whichever is available). The fitted network is moved to the CPU, so it pickles and transforms anywhere.
        trainer_params: More ``lightning.Trainer`` arguments (``gradient_clip_val``, ``precision``, ...); training goes
            through :func:`~har_datasets.models.deep.training.fit_module`, like every network in the library.
        random_state: Seed for initialisation and shuffling. Fitting does not change the global random state of
            torch, numpy or ``random``.
        fs: Unused; accepted for a uniform extractor interface.
        channel_names: Unused; accepted for a uniform extractor interface.

    Attributes:
        mean_, scale_: Per-channel standardisation from the training windows, shaped ``(channels, 1)``.
        net_: The trained :class:`~har_datasets.features.learned.autoencoder_network.ConvAutoencoder` (on the CPU, in
            eval mode).
        loss_curve_: Mean reconstruction error (standardised units, MSE) per epoch.
    """

    def __init__(
        self,
        code: int = 64,
        width: int = 16,
        epochs: int = 10,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        device: str | None = None,
        trainer_params: Mapping[str, Any] | None = None,
        random_state: int = 0,
        fs: float | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.code = code
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device
        self.trainer_params = trainer_params
        self.random_state = random_state
        self.fs = fs
        self.channel_names = channel_names

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    def _standardise(self, X: ArrayLike) -> torch.Tensor:
        _require_torch()
        import torch

        arr = check_windows(X)
        return torch.from_numpy(((arr - self.mean_) / self.scale_).astype(np.float32))

    def _check_fitted(self, X: ArrayLike) -> FloatArray:
        """``X`` as windows of the shape seen in ``fit``."""
        check_is_fitted(self)
        arr = check_windows(X)
        if arr.shape[1:] != (self.n_features_in_, self.n_timesteps_):
            raise ValueError(
                f"X has windows of shape {arr.shape[1:]}, but {type(self).__name__} was fitted on "
                f"{(self.n_features_in_, self.n_timesteps_)} (channels, time)"
            )
        return arr

    net_: ConvAutoencoder

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Train the autoencoder on the windows (labels are ignored).

        Raises:
            ImportError: Without PyTorch (the ``torch`` extra).
        """
        _require_torch()
        from har_datasets.models.deep.training import seeded

        arr = check_windows(X)
        self.n_features_in_, self.n_timesteps_ = int(arr.shape[1]), int(arr.shape[2])
        self.mean_ = arr.mean(axis=(0, 2))[:, None]
        self.scale_ = arr.std(axis=(0, 2))[:, None] + 1e-8
        with seeded(self.random_state):
            self._train(self._standardise(arr), arr.shape)
        return self

    def _train(self, data: torch.Tensor, shape: tuple[int, ...]) -> None:
        from torch.utils.data import DataLoader, TensorDataset

        from har_datasets.features.learned.autoencoder_network import AutoencoderModule, ConvAutoencoder
        from har_datasets.models.deep.training import fit_module

        net = ConvAutoencoder(shape[1], shape[2], self.width, self.code)
        module = AutoencoderModule(net, lr=self.lr, weight_decay=self.weight_decay)
        loader = DataLoader(TensorDataset(data), batch_size=self.batch_size, shuffle=True)
        fitted = fit_module(
            module, loader, epochs=self.epochs, accelerator=self.device, trainer_params=self.trainer_params
        )
        self.loss_curve_: list[float] = [epoch["train_loss"] for epoch in fitted.history]
        for epoch, loss in enumerate(self.loss_curve_):
            logger.debug("autoencoder epoch {}: reconstruction mse {:.4f}", epoch, loss)
        self.net_ = net.cpu().eval()

    def _apply(self, X: ArrayLike, encode: bool) -> FloatArray:
        data = self._standardise(self._check_fitted(X))
        import torch

        with torch.no_grad():
            parts = [(self.net_.encode(b) if encode else self.net_(b)).numpy() for b in torch.split(data, 1024)]
        if not parts:
            return np.empty((0, self.code) if encode else tuple(data.shape))
        out: FloatArray = np.concatenate(parts).astype(np.float64)
        return out

    def transform(self, X: ArrayLike) -> FloatArray:
        """The code of every window: ``(n_windows, code)``."""
        return self._apply(X, encode=True)

    def reconstruct(self, X: ArrayLike) -> FloatArray:
        """Windows decoded from their codes, in the original units."""
        rebuilt: FloatArray = self._apply(X, encode=False) * self.scale_ + self.mean_
        return rebuilt

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> StrArray:
        """``code00``, ``code01``, ..."""
        return np.asarray([f"code{k:02d}" for k in range(self.code)], dtype=str)
