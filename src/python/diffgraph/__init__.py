"""Differentiable graph: topology learned via Gumbel-Softmax, then exported to
the C++ engine as a plain hard graph. Imports are lazy so that importing the
package does not pull in PyTorch.
"""

from __future__ import annotations

import importlib

#: Public name -> module providing it.
_EXPORTS = {
    "HardGraph": ".export",
    "apply_float": ".export",
    "apply_int": ".export",
    "ALL_OPS": ".model",
    "HARD_OPS": ".model",
    "OPS": ".model",
    "SOFT_OPS": ".model",
    "DifferentiableGraph": ".model",
    "RefineResult": ".refine",
    "TruthTable": ".refine",
    "refine": ".refine",
    "TASKS": ".tasks",
    "Task": ".tasks",
    "get_task": ".tasks",
    "Candidate": ".train",
    "TrainConfig": ".train",
    "TrainResult": ".train",
    "evaluate": ".train",
    "train": ".train",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
