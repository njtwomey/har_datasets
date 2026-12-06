"""The escape hatch: ``Apply`` calls any importable function as a step."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any, Literal

from pydantic import Field, JsonValue

from har_datasets.core.component import import_target
from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import Step, register_step


@register_step
class Apply(Step):
    """Call any importable ``function(ds, **params) -> HARDataset``: the escape hatch for custom preprocessing.

    The cache key covers the import path, ``params``, ``version`` and the function's source code, so editing the
    function gives new keys. Code it calls is not covered: bump ``version`` when a helper's behaviour changes.

    Channels: whatever the function returns; :meth:`Flow.trace <har_datasets.flows.Flow.trace>` shows them.

    Example::

        Apply(function="my_project.preprocessing:remove_spikes", params={"threshold": 6.0})
    """

    kind: Literal["apply"] = "apply"
    function: str
    params: dict[str, JsonValue] = Field(default_factory=dict)
    version: str = "1"

    def _key_extra(self) -> dict[str, Any]:
        """A hash of the function's source code (of its bytecode where the source cannot be read)."""
        return {"code": source_hash(import_target(self.function))}

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        out = import_target(self.function)(ds, **self.params)
        if not isinstance(out, HARDataset):
            raise TypeError(f"{self.function} returned {type(out).__name__}, expected HARDataset")
        return out


def source_hash(fn: object) -> str:
    """A short hash of a function's (or class's) source code; of its bytecode where the source is unavailable."""
    try:
        text = inspect.getsource(fn)  # type: ignore[arg-type]
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        text = repr((code.co_code, code.co_consts)) if code is not None else ""
    return hashlib.sha256(text.encode()).hexdigest()[:16]
