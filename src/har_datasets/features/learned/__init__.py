"""Learned features: representations fitted to training windows, then applied to any window.

Unlike every other extractor in this package these are *stateful*: what they compute depends on the windows
they were fitted on. :func:`~har_datasets.evaluation.fit_evaluate` therefore fits them inside each outer fold,
on that fold's training subjects only, and caches the fitted extractor by those subjects, so the same fold
reuses it and a different fold never does.

* :class:`SparseCodingFeatures`: a dictionary of short multichannel motion patterns ("atoms"); each window is
  described by how strongly each atom is used along it (patch-wise sparse coding, a cheap stand-in for
  convolutional sparse coding)
* :class:`ConvAutoencoderFeatures`: the bottleneck of a 1D convolutional autoencoder. It needs PyTorch (the ``torch``
  extra) to fit or transform, but not to be imported or configured: torch is imported when it is first used.
"""

from har_datasets.features.learned.autoencoder import ConvAutoencoderFeatures
from har_datasets.features.learned.sparse_coding import SparseCodingFeatures

__all__ = ["ConvAutoencoderFeatures", "SparseCodingFeatures"]
