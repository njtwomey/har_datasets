"""PyTorch architectures for windowed sensor data, and :func:`build_network`, which builds yours too.

All take ``(batch, channels, time)`` input and return class logits.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from har_datasets.core.component import Target, call_with_context, import_target


def _conv_bn_relu(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2), nn.BatchNorm1d(c_out), nn.ReLU())


class FCN(nn.Module):
    """Fully convolutional network (Wang et al., 2017): three conv blocks and global average pooling.

    Args:
        n_channels: Input channels.
        n_classes: Output classes.
        width: Filters in the first and last block (the middle block has twice as many).
        dropout: Dropout before the classifier.
    """

    def __init__(self, n_channels: int, n_classes: int, width: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _conv_bn_relu(n_channels, width, 7), _conv_bn_relu(width, 2 * width, 5), _conv_bn_relu(2 * width, width, 3)
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, n_classes))

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits for ``x`` shaped ``(batch, channels, time)``."""
        out: Tensor = self.head(self.body(x).mean(dim=-1))
        return out


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            _conv_bn_relu(c_in, c_out, 7),
            _conv_bn_relu(c_out, c_out, 5),
            nn.Conv1d(c_out, c_out, 3, padding=1),
            nn.BatchNorm1d(c_out),
        )
        self.skip: nn.Module = (
            nn.Sequential(nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out)) if c_in != c_out else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.convs(x) + self.skip(x))


class ResNet1D(nn.Module):
    """1D residual network (Wang et al., 2017): three residual blocks and global average pooling.

    Args:
        n_channels: Input channels.
        n_classes: Output classes.
        width: Filters in the first block (later blocks use twice as many).
        dropout: Dropout before the classifier.
    """

    def __init__(self, n_channels: int, n_classes: int, width: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _ResBlock(n_channels, width), _ResBlock(width, 2 * width), _ResBlock(2 * width, 2 * width)
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits for ``x`` shaped ``(batch, channels, time)``."""
        out: Tensor = self.head(self.body(x).mean(dim=-1))
        return out


class DeepConvLSTM(nn.Module):
    """DeepConvLSTM (Ordóñez & Roggen, 2016): per-channel temporal convolutions followed by two LSTM layers.

    Args:
        n_channels: Input channels.
        n_classes: Output classes.
        filters: Convolution filters.
        hidden: LSTM hidden size.
        dropout: Dropout before and between the LSTM layers.
    """

    def __init__(
        self, n_channels: int, n_classes: int, filters: int = 64, hidden: int = 128, dropout: float = 0.5
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(4):
            layers += [nn.Conv2d(1 if i == 0 else filters, filters, (5, 1)), nn.ReLU()]
        self.conv = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(filters * n_channels, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits for ``x`` shaped ``(batch, channels, time)`` (time must be > 16)."""
        h = self.conv(x.transpose(1, 2).unsqueeze(1))  # (N, F, T', C)
        h = h.permute(0, 2, 1, 3).flatten(2)  # (N, T', F*C)
        out, _ = self.lstm(self.dropout(h))
        logits: Tensor = self.head(out[:, -1])
        return logits


#: architecture name -> module class
ARCHITECTURES: dict[str, type[nn.Module]] = {"fcn": FCN, "resnet": ResNet1D, "deepconvlstm": DeepConvLSTM}


def build_network(
    network: str | Target | nn.Module,
    *,
    n_channels: int,
    n_classes: int,
    n_timesteps: int | None = None,
    **params: Any,  # noqa: ANN401 - the network's own arguments
) -> nn.Module:
    """Build a network: one of :data:`ARCHITECTURES`, or your own.

    Args:
        network: A name in :data:`ARCHITECTURES`; a ``torch.nn.Module`` class, or a function returning a module; the
            import path of either (``"my_project.nets:TinyCNN"``); or a built module (returned as it is).
        n_channels: Input channels, passed if the class or function has an argument of that name.
        n_classes: Output classes, likewise.
        n_timesteps: Window length in samples, likewise (None: not passed).
        **params: The network's own arguments (``width=64``).

    Returns:
        The network: a module mapping ``(batch, channels, time)`` to ``(batch, n_classes)`` logits.

    Raises:
        KeyError: For a name that is neither an architecture nor an import path.
        TypeError: If the result is not a ``torch.nn.Module``, or a built module is given ``params``.

    Example:
        >>> build_network("fcn", n_channels=3, n_classes=4, width=8)(torch.zeros(2, 3, 50)).shape
        torch.Size([2, 4])
    """
    if isinstance(network, nn.Module):
        if params:
            raise TypeError("network_params are for a network class or function: this network is already built")
        return network
    if isinstance(network, str):
        if network in ARCHITECTURES:
            target: Target = ARCHITECTURES[network]
        elif "." in network or ":" in network:
            target = import_target(network)
        else:
            raise KeyError(
                f"Unknown network {network!r}: a name in {sorted(ARCHITECTURES)}, a torch.nn.Module class or function, "
                "or the import path of one (such as 'my_project.nets:TinyCNN')"
            )
    else:
        target = network
    context = {"n_channels": n_channels, "n_classes": n_classes, "n_timesteps": n_timesteps}
    net = call_with_context(target, params, context)
    if not isinstance(net, nn.Module):
        raise TypeError(f"The network built a {type(net).__name__}, not a torch.nn.Module")
    return net
