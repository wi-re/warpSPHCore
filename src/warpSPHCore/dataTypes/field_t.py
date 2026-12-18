"""Cached Warp views of Torch tensor storage.

``fieldRegistry.acquireView`` attaches a cache entry to the owning tensor.
It checks pointer, shape, strides and dtype before reusing a view.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional

import torch
import warp as wp


class Role(Enum):
    """A Field holds the primal view. JVP tangents are passed separately."""
    PRIMAL = 0


from ..enumTypes import ExecutionMode


class FieldKind(Enum):
    """Storage categories used by the null-field registry."""
    SCALAR = 0
    VECTOR = 1
    MATRIX = 2
    INT32 = 3
    INT64 = 4
    VEC2I = 5
    VEC3I = 6
    VEC3L = 7
    BOOL = 8


def _no_field():
    return None


class Field:
    """A Warp view backed by a Torch tensor.

    An attached field belongs to the tensor and leaves its owner reference
    empty to avoid a cycle. A standalone field retains its owning tensor.
    """

    __slots__ = ("views", "_ptr", "_shape", "_strides", "_dtype", "_owner")

    def __init__(
        self,
        view: "wp.array",
        ptr: int,
        shape: tuple,
        strides: tuple,
        dtype: torch.dtype,
        owner: Optional[torch.Tensor] = None,
    ):
        self.views: Dict[Role, "wp.array"] = {Role.PRIMAL: view}
        self._ptr = ptr
        self._shape = shape
        self._strides = strides
        self._dtype = dtype
        self._owner = owner

    def matches(self, t: torch.Tensor) -> bool:
        """Check that the tensor still matches the cached storage view."""
        return (
            t.data_ptr() == self._ptr
            and tuple(t.shape) == self._shape
            and tuple(t.stride()) == self._strides
            and t.dtype == self._dtype
        )

    def view(self, role: Role = Role.PRIMAL) -> "wp.array":
        return self.views[role]

    # Discard device pointers on copy or pickle. A restored tensor rebuilds
    # its view on the next acquisition.
    def __copy__(self):
        return None

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_no_field, ())
