"""Shared profiling and call-audit sections.

Enable Torch profiler labels with ``WARPSPHCORE_PROFILING=1`` before import.
The call audit can also record these sections. With both disabled, the
wrapper returns a no-op context manager.

Keep this module at package scope so utilities can use it during backend
initialization without importing the autograd package.
"""

import os
from contextlib import nullcontext

from . import callAudit

PROFILING = os.environ.get("WARPSPHCORE_PROFILING", "0") == "1"

if PROFILING:
    from torch.profiler import record_function as _torchRecordFunction
else:
    _torchRecordFunction = None


def record_function(name):
    """A named section: the torch profiler's (`WARPSPHCORE_PROFILING=1`), the call audit's
    (`WARPSPHCORE_AUDIT=1` or `callAudit.enable()`: ops, kernel launches and host syncs per
    section, see `callAudit`), or a `nullcontext` (the default)."""
    if callAudit.enabled:
        return callAudit.section(name, _torchRecordFunction(name) if PROFILING else None)
    if callAudit._autoEnable:
        callAudit._autoEnable = False
        callAudit.enable()
        return callAudit.section(name, _torchRecordFunction(name) if PROFILING else None)
    return _torchRecordFunction(name) if PROFILING else nullcontext()
