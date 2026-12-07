# %% [markdown]
# # 16 · Neural networks: built in, your own, and your own training
#
# A network here is a scikit-learn classifier, ``TorchClassifier``, with PyTorch Lightning inside. So it goes
# through everything else in the library unchanged: ``hd.fit_evaluate`` with folds by subject, early stopping on a
# validation split of the *training* subjects, the model cache, descriptions as data (``Component``) and
# ``hd.compare``. What you can replace, from the least to the most:
#
# | to change | use |
# |---|---|
# | the architecture's size | ``TorchClassifier("resnet", network_params={"width": 32})`` |
# | the architecture | ``network=`` your ``nn.Module`` class, a function returning one, or the import path of either |
# | the loss, the optimiser, the training step | ``module=`` a ``LightningModule`` (subclass ``HARClassifierModule``) |
# | the trainer | ``trainer_params=`` (callbacks, gradient clipping, precision, ...) |
# | everything | Lightning directly: ``HARDataModule`` + any module + ``fit_module``, the base trainer |
#
# The data: UCI-HAR's accelerometer and gyroscope at 50 Hz in 2.56 s windows, on the dataset's own split (21
# subjects to train on, 9 to test).

# %%
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # keep the tutorial output readable (set before importing the libraries)

import lightning as L
import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

import har_datasets as hd
from har_datasets import viz
from har_datasets.flows import get_flow
from har_datasets.models import Component
from har_datasets.models.deep import HARClassifierModule, HARDataModule, TorchClassifier, fit_module
from har_datasets.models.deep.training import default_accelerator
from har_datasets.viz.style import INK_SECONDARY, SERIES, legend_above, style_axes, title

# The default data location (./.data_caches) is relative to the working directory: run from the repo root.
while not Path("pyproject.toml").exists() and Path.cwd() != Path.cwd().parent:
    os.chdir("..")

pd.set_option("display.precision", 3)
plt.rcParams["figure.dpi"] = 100
cache = hd.Cache(models=True)  # fitted models are stored too: a repeated evaluation loads them

w = get_flow("standard")(hd.load("uci_har"), cache=cache)
folds = hd.Folds.make(w, "predefined")
print(w)
print("test subjects:", folds.test[0])
print("training on:", default_accelerator())

# %% [markdown]
# ## 1 · A built-in network, evaluated like any model
#
# The reference is a random forest on the ``hand_crafted`` features. The networks see the raw windows (no
# ``features=``), standardised per channel on the training windows. Every fit holds out 15% of the training
# subjects to stop early, and keeps the weights of its best epoch.

# %%
forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0)
results = {"hand_crafted + forest": hd.fit_evaluate(w, forest, features="hand_crafted", strategy=folds, cache=cache)}
for network in ["fcn", "resnet"]:
    results[network] = hd.fit_evaluate(w, TorchClassifier(network, epochs=30), strategy=folds, cache=cache)
pd.DataFrame({name: r.summary()["mean"][["f1_macro", "accuracy"]] for name, r in results.items()}).T

# %% [markdown]
# ## 2 · Your own network
#
# Any ``nn.Module`` that maps ``(batch, channels, time)`` windows to class logits. Its constructor gets whichever of
# ``n_channels``, ``n_classes`` and ``n_timesteps`` it asks for, plus ``network_params``. A function that returns a
# module works too.


# %%
class TinyCNN(nn.Module):
    """Three dilated convolutions, then the average and the maximum over time."""

    def __init__(self, n_channels: int, n_classes: int, width: int = 32) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, dilation in enumerate([1, 2, 4]):
            layers += [nn.Conv1d(n_channels if i == 0 else width, width, 7, padding=3 * dilation, dilation=dilation),
                       nn.BatchNorm1d(width), nn.ReLU()]  # fmt: skip
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


def gru(n_channels: int, n_classes: int, hidden: int = 64) -> nn.Module:
    """A function works as well as a class: it returns the module."""
    return GRUClassifier(n_channels, n_classes, hidden)


class GRUClassifier(nn.Module):
    """A convolution to shorten the sequence, then a GRU whose last state is classified."""

    def __init__(self, n_channels: int, n_classes: int, hidden: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_channels, hidden, 5, stride=2, padding=2), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, last = self.gru(self.conv(x).transpose(1, 2))
        return self.head(last[-1])


tiny = TorchClassifier(TinyCNN, network_params={"width": 64}, epochs=30)
results["TinyCNN (a class in this notebook)"] = hd.fit_evaluate(w, tiny, strategy=folds, cache=cache)
results["gru (a function in this notebook)"] = hd.fit_evaluate(
    w, TorchClassifier(gru, network_params={"hidden": 64}, epochs=30), strategy=folds, cache=cache
)

# %% [markdown]
# **Described as data.** A class or function given as a parameter is kept as it is, and written down as its import
# path. That is what the model cache keys on (with a hash of its source code, so editing the class retrains it) and
# what an experiment record stores:

# %%
print(Component.from_object(tiny).model_dump_json(indent=2))

# %% [markdown]
# A lambda, or a class defined inside a function, has no import path. It still trains, but it cannot be described,
# so its fitted folds are not cached:

# %%
try:
    Component.from_object(TorchClassifier(lambda n_channels, n_classes: TinyCNN(n_channels, n_classes)))
except TypeError as error:
    print(error)

# %% [markdown]
# ## 3 · Your own training
#
# ``HARClassifierModule`` is the ``LightningModule`` that trains every network by default: cross-entropy with label
# smoothing, AdamW and a one-cycle learning-rate schedule. Subclass it and override what you want to change;
# arguments of your own come in through ``module_params``.
#
# * **The loss**: the focal loss (Lin et al., 2017) weights each window by how wrong the network still is about it,
#   ``(1 − p)^γ``, so the easy windows stop dominating.
# * **The training step**: mixup (Zhang et al., 2018) trains on blends of two windows, with the same blend of their
#   labels.
#
# ``trainer_params`` go to Lightning's ``Trainer``. Callbacks are best given as classes (one is built for each fit),
# so the classifier stays describable and cacheable. What a callback logs ends up in the model's ``history_``, with
# the losses and accuracies.


# %%
class FocalLoss(HARClassifierModule):
    """Cross-entropy, down-weighted where the network is already right: ``−(1 − p)^γ log p``."""

    def __init__(self, *args, gamma: float = 2.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gamma = gamma

    def loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
        return (-((1 - log_p.exp()) ** self.gamma) * log_p).mean()


class Mixup(HARClassifierModule):
    """Train on ``λ x_i + (1 − λ) x_j`` against ``λ y_i + (1 − λ) y_j``, with ``λ ~ Beta(α, α)``."""

    def __init__(self, *args, alpha: float = 0.4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.alpha = alpha

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        lam = float(torch.distributions.Beta(self.alpha, self.alpha).sample())
        other = torch.randperm(len(y), device=x.device)
        logits = self(lam * x + (1 - lam) * x[other])
        loss = lam * self.loss(logits, y) + (1 - lam) * self.loss(logits, y[other])
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(y))
        return loss


class LearningRate(L.Callback):
    """Log the learning rate at the end of every epoch."""

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        pl_module.log("lr", trainer.optimizers[0].param_groups[0]["lr"])


focal = TorchClassifier(
    "resnet",
    module=FocalLoss,
    module_params={"gamma": 2.0},
    trainer_params={"gradient_clip_val": 1.0, "callbacks": [LearningRate]},
    epochs=30,
)
results["resnet + focal loss"] = hd.fit_evaluate(w, focal, strategy=folds, cache=cache)
mixup = TorchClassifier("resnet", module=Mixup, module_params={"alpha": 0.4}, epochs=30)
results["resnet + mixup"] = hd.fit_evaluate(w, mixup, strategy=folds, cache=cache)

# %% [markdown]
# Every fitted model keeps its training history: one row per epoch, with whatever the module and the callbacks
# logged. The model cache gives the fitted model of a fold back (``Evaluation.model``):

# %%
fitted = results["resnet + focal loss"].model(0, cache)
history = pd.DataFrame(fitted.history_).set_index("epoch")

fig, (loss_ax, lr_ax) = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
for i, column in enumerate(["train_loss", "val_loss"]):
    loss_ax.plot(history.index, history[column], color=SERIES[i], linewidth=2, label=column.replace("_", " "))
loss_ax.axvline(fitted.best_epoch_, color=INK_SECONDARY, linestyle="--", linewidth=1, label="best epoch (kept)")
loss_ax.set_xlabel("epoch")
loss_ax.set_ylabel("focal loss")
pad = legend_above(loss_ax, ncols=3)
style_axes(loss_ax)
title(loss_ax, "resnet + focal loss", pad=pad)
lr_ax.plot(history.index, history["lr"], color=SERIES[0], linewidth=2)
lr_ax.set_xlabel("epoch")
lr_ax.set_ylabel("learning rate at the epoch's end")
style_axes(lr_ax)
title(lr_ax, "the one-cycle schedule, as the LearningRate callback logged it", pad=pad)
plt.show()
print(f"trained {fitted.epochs_trained_} epochs; kept epoch {fitted.best_epoch_}")
history.tail(3)

# %% [markdown]
# ## 4 · Lightning directly: the base trainer
#
# ``TorchClassifier`` is a thin layer over two pieces you can use on their own. ``HARDataModule`` serves windows to
# Lightning: it standardises them on the training windows, augments the training batches and splits the validation
# subjects off. ``fit_module`` trains *any* ``LightningModule`` with Lightning's ``Trainer``, quietly, with early
# stopping and the best epoch's weights kept in memory, and returns the history. Anything Lightning supports (your own
# ``training_step``, several optimisers, other callbacks, other data) works here.

# %%
((_, (train_idx, test_idx)),) = folds.indexed_splits(w)
data = HARDataModule.from_windows(w, train_idx=train_idx, test_idx=test_idx, batch_size=128)
module = Mixup(
    TinyCNN, n_channels=data.n_channels, n_classes=len(data.classes), network_params={"width": 64}, alpha=0.4
)
start = time.perf_counter()
result = fit_module(module, data, epochs=30, patience=8, seed=0)
print(
    f"{time.perf_counter() - start:.0f} s: best epoch {result.best_epoch} of {result.epochs}, "
    f"val_loss {result.best_score:.3f}"
)

module.eval()
with torch.no_grad():
    predicted = torch.cat([module(x.to(module.device)).argmax(dim=1).cpu() for x, _ in data.test_dataloader()])
truth = data.targets[test_idx]
print(f"test macro F1 {f1_score(truth, predicted.numpy(), average='macro'):.3f}")

# %% [markdown]
# ## 5 · Comparing them
#
# All the evaluations above go into ``hd.compare`` like any others: per test subject, against the forest.

# %%
scores = pd.DataFrame({name: r.summary()["mean"][["f1_macro", "accuracy"]] for name, r in results.items()}).T
cols = ["a", "b", "mean_difference", "ci_low", "ci_high", "wins", "losses", "p_adjusted", "significant"]
comparison = hd.compare(results, "f1_macro", reference="hand_crafted + forest")
_ = viz.plot_differences(comparison)
plt.show()
display(scores.sort_values("f1_macro", ascending=False))
comparison.table()[cols]

# %% [markdown]
# Evaluations are cached by their description, so asking again loads the fitted models instead of training:

# %%
start = time.perf_counter()
again = hd.fit_evaluate(
    w, TorchClassifier(TinyCNN, network_params={"width": 64}, epochs=30), strategy=folds, cache=cache
)
print(f"{time.perf_counter() - start:.1f} s, macro F1 {again.summary().loc['f1_macro', 'mean']:.3f} (as before)")

# %% [markdown]
# ## What this shows
#
# * **The networks are first-class models.** They are evaluated, cached, described and compared exactly like the
#   forest. On UCI-HAR's own split (twelve classes, the short postural transitions included), the built-in ResNet and
#   FCN reach 0.79 to 0.80 macro F1, level with a random forest on the ``hand_crafted`` features (0.78). None of the
#   differences is significant over the nine test subjects.
# * **Everything can be replaced, in a few lines and in place.** A network class or function defined in the notebook,
#   a module with another loss (the focal loss gave the best accuracy, 0.91) or another training step (mixup, which
#   did not help here), and a callback, all went through the same ``fit_evaluate``. The descriptions name them by
#   import path, so the model cache works for them too, and follows edits to their code.
# * **Lightning is underneath, not hidden.** ``fit_module`` trains any ``LightningModule`` on a ``HARDataModule``, so
#   anything Lightning can do (other data, several optimisers, other callbacks) fits in. ``examples/deep_learning.py``
#   does the same from a script.
