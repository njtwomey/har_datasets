"""Lazy package attributes (PEP 562): a package's names are imported on first use, not when the package is.

A package lists what it exports as ``name -> "module"`` (or ``"module:attribute"`` for another attribute name) and
defines its module-level ``__getattr__`` and ``__dir__`` with :func:`load_export` and :func:`export_names`, so
``import har_datasets`` stays cheap while ``hd.load``, ``from har_datasets import Flow``, ``hd.flows`` and ``dir(hd)``
work as if everything had been imported. Type checkers see the names through ``if TYPE_CHECKING:`` imports.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
from collections.abc import Mapping


def load_export(package: str, name: str, exports: Mapping[str, str]) -> object:
    """Import an exported name, or a submodule, of ``package`` and keep it as an attribute of the package.

    Args:
        package: The package's ``__name__``.
        name: The attribute asked for.
        exports: Exported name -> module that defines it (``"module:attribute"`` for another name there).

    Raises:
        AttributeError: If the package exports no such name and has no such submodule.
    """
    target = exports.get(name)
    if target is not None:
        module, _, attribute = target.partition(":")
        value = getattr(importlib.import_module(module), attribute or name)
    elif not name.startswith("__") and importlib.util.find_spec(f"{package}.{name}") is not None:
        value = importlib.import_module(f"{package}.{name}")
    else:
        raise AttributeError(f"module {package!r} has no attribute {name!r}")
    setattr(sys.modules[package], name, value)  # later uses find it without coming back here
    return value


def export_names(package: str, exports: Mapping[str, str]) -> list[str]:
    """What ``dir(package)`` lists: its attributes so far, plus every export and submodule (loaded or not)."""
    module = sys.modules[package]
    submodules = {m.name for m in pkgutil.iter_modules(getattr(module, "__path__", []))}
    return sorted({*vars(module), *exports, *submodules})
