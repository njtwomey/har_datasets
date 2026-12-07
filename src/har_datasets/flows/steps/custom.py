"""The escape hatch: ``Apply`` calls your own function or class as a step."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, JsonValue, model_validator

from har_datasets.core.component import Target, import_target, reference, source_hash
from har_datasets.core.dataset import HARDataset
from har_datasets.flows.steps.base import Step, register_step


@register_step
class Apply(Step):
    """Call your own function or class on the dataset: the escape hatch for custom preprocessing.

    ``function`` is a function or a class, or the import path of either (``"my_project.preprocessing:remove_spikes"``):

    * a **function** is called as ``function(ds, **params)``;
    * a **class** is constructed as ``cls(**init_params)``, and the instance is called as ``instance(ds, **params)``
      (or its method ``method``, such as ``"transform"``).

    Either returns a :class:`~har_datasets.core.dataset.HARDataset`. The step holds the import path, not the object,
    so it is written to JSON and read back like every other step, and its JSON says which code ran. A
    ``functools.partial`` of a function or class is taken apart into its target and keyword arguments. A lambda, or a
    function or class defined inside another function, has no import path and is refused: define it with ``def`` (or
    ``class``) at the top level of a module or a notebook. A notebook's functions import from ``__main__``, so a flow
    that uses them loads back only where they are defined again.

    The cache key covers the import path, both sets of parameters, ``method``, ``version`` and the source code of the
    function or class, so editing it gives new keys. Code it calls is not covered: bump ``version`` when a helper's
    behaviour changes.

    Channels: whatever the function returns; :meth:`Flow.trace <har_datasets.flows.Flow.trace>` shows them.

    Example::

        Apply(function=remove_spikes, params={"threshold": 6.0})
        Apply(function=SpikeRemover, init_params={"threshold": 6.0})
        Apply(function="my_project.preprocessing:SpikeRemover", init_params={"threshold": 6.0})
    """

    OMIT_DEFAULT = ("init_params", "method")
    kind: Literal["apply"] = "apply"
    function: str = Field(description="Import path of the function or class (given the function or class, its path)")
    init_params: dict[str, JsonValue] = Field(default_factory=dict, description="Arguments that construct a class")
    params: dict[str, JsonValue] = Field(default_factory=dict, description="Arguments of the call on the dataset")
    method: str = Field("__call__", description="The constructed instance's method to call (classes only)")
    version: str = "1"

    if TYPE_CHECKING:  # what the constructor accepts: the function or class itself, or its import path

        def __init__(
            self,
            *,
            function: str | Target | functools.partial[object],
            init_params: dict[str, JsonValue] = ...,
            params: dict[str, JsonValue] = ...,
            method: str = ...,
            version: str = ...,
            kind: Literal["apply"] = ...,
        ) -> None: ...

    @model_validator(mode="before")
    @classmethod
    def _import_path(cls, data: Any) -> Any:  # noqa: ANN401 - whatever pydantic was given
        """A function or class (or a partial of one) as its import path and arguments.

        Raises:
            TypeError: For a lambda, a nested function or anything else without an import path, or a partial with
                positional arguments.
        """
        if not isinstance(data, dict) or isinstance(data.get("function"), str) or data.get("function") is None:
            return data
        data = dict(data)
        target = data["function"]
        if isinstance(target, functools.partial):
            if target.args:
                raise TypeError("Apply takes a partial with keyword arguments only (the dataset comes first)")
            into = "init_params" if isinstance(target.func, type) else "params"
            data[into] = {**target.keywords, **data.get(into, {})}
            target = target.func
        data["function"] = reference(target)
        return data

    def _key_extra(self) -> dict[str, Any]:
        """A hash of the function's (or class's) source code (of its bytecode where the source cannot be read)."""
        return {"code": source_hash(import_target(self.function))}

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step.

        Raises:
            TypeError: If a function is given ``init_params`` or ``method``, or the call returns something else than a
                dataset.
        """
        target = import_target(self.function)
        if isinstance(target, type):
            call = getattr(target(**self.init_params), self.method)
        elif self.init_params or self.method != "__call__":
            raise TypeError(f"{self.function} is a function: init_params and method are for classes (pass params)")
        else:
            call = target
        out = call(ds, **self.params)
        if not isinstance(out, HARDataset):
            raise TypeError(f"{self.function} returned {type(out).__name__}, expected HARDataset")
        return out


__all__ = ["Apply", "source_hash"]
