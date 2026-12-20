"""Differentiable SPH operators and neighbor search for PyTorch tensors.

Install ``warpSPHCore[warp]`` to use the default Warp backend. Set
``WARPSPHCORE_BACKEND=native`` before importing the package to select the C++
backend, which runs without Warp.
"""

from ._backend import BACKEND as backend, OPERATORS as operator_backend

__version__ = "0.8.0"

if backend == "native":
    from .native import *
    from .native import __all__
else:
    import importlib.util as _import_util
    if _import_util.find_spec("warp") is None:
        raise ImportError(
            "The default backend requires warp-lang; install warpSPHCore[warp], "
            "or select WARPSPHCORE_BACKEND=native before import for the native backend."
        )
    # Convenience re-exports of the most commonly used symbols

    # Keep profiling initialized before utility and autograd imports.
    from . import profiling as _profiling  # noqa: F401

    submodules = []
    # Type related submodules
    from .type_config import *
    submodules.append(type_config)
    from .dataTypes import *
    submodules.append(dataTypes)
    from .enumTypes import *
    submodules.append(enumTypes)

    # General utility submodules
    from .util import *
    submodules.append(util)
    from .math import *
    submodules.append(math)
    from .sampling import *
    submodules.append(sampling)

    # Autograd submodules
    from .autograd import *
    submodules.append(autograd)

    # SPH submodules
    from .kernels import *
    submodules.append(kernels)
    from .radiusSearch import *
    submodules.append(radiusSearch)
    from .operations import *
    submodules.append(operations)

    # SPH correction submodules
    from .crk import *
    submodules.append(crk)
    from .renorm import *
    submodules.append(renorm)
    from .polyfit import *
    submodules.append(polyfit)

    # Specific math operations
    from .pinv import *
    submodules.append(pinv)
    from .linalg import *
    submodules.append(linalg)

    __all__ = []

    for submodule in submodules:
        __all__.extend(getattr(submodule, '__all__', []))
