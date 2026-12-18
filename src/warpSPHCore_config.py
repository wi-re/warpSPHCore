"""Pre-import configuration for warpSPHCore.

Usage:

    import warpSPHCore_config as swc
    swc.configure(precision="float64")

    import warpSPHCore

This avoids environment variables while still configuring types before
`warpSPHCore` modules are imported.
"""

from __future__ import annotations

from typing import Optional


precision: Optional[str] = None


def configure(*, precision: Optional[str] = None, dim: Optional[int | str] = None) -> None:
    """Set the precision override used at import.

    The legacy ``dim`` keyword is ignored. Spatial dimension is inferred from
    the inputs to each operation.
    """
    globals()["precision"] = precision


__all__ = ["precision", "configure"]
