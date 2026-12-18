"""Meshless finite-mass (MFM) / finite-volume (MFV) SPH (Hopkins 2015).

The differentiable Torch reference and the compiled Warp and native backends
implement the same scheme. Warp execution is forward-only. Native execution
supports first-order products on eligible flat CSR with no closure projection.

The public API, grouped for the frontend hand-over (COMPRESSIBLE_SPH_PLAN
Track E0). The frontend imports these; it does not copy the modules.

Torch reference (differentiable)
    MeshlessGeometry, mfmRates, primitives, conserved, signalTimestep,
    starState, faceFlux, robustFaceFlux,
    conditionBeta, slopeLimiter, pairLimit,
    kernelWeight, kernelDerivative, SUPPORTED_KERNELS

Warp backend (forward only)
    MeshlessWarp        stepper: build / residual / gradients / rates / timestep
    mfmMomentsWarp      per-particle moments (omega, Ehat, neighbour count)
    mfmGradientsWarp    matrix least-squares gradients (rho, v, P)
    mfmLimiterWarp      App. B limiter factors (aRho, aVel, aP)
    mfmFluxWarp         face fluxes and the conservative dQ/dt assembly
    mfmTimestepWarp     per-particle CFL step 2 C h / v_sig

Face geometry (@wp.func; a frontend pair loop imports these, never copies)
    faceVector, guardedFace, pairFace

Native process
    MeshlessNative      compiled moments, gradients, limiter factors and rates
                        with scoped first-order AD; MeshlessWarp aliases it
"""

from .kernels import kernelWeight, kernelDerivative, SUPPORTED_KERNELS
from .geometry import MeshlessGeometry
from .limiters import conditionBeta, slopeLimiter, pairLimit
from .riemann import starState, faceFlux, robustFaceFlux
from .scheme import mfmRates, primitives, conserved, signalTimestep
from .._backend import BACKEND
if BACKEND == 'native':
    from .backend import Meshless as MeshlessNative
    MeshlessWarp = MeshlessNative  # compatibility for existing backend-opaque callers
    from .native.nt_mfm import (mfmMomentsNative, mfmGradientsNative, mfmLimiterNative,
        mfmFluxNative,mfmTimestepNative,mfmClosureResidualNative,mfmClosureWeightsNative,
        mfmClosureMatvecNative,mfmCoarseStencilNative)
else:
    from .warpBackend import MeshlessWarp
    from .wp_mfm import (faceVector, guardedFace, pairFace,
                         mfmMomentsWarp, mfmGradientsWarp, mfmLimiterWarp, mfmFluxWarp, mfmTimestepWarp)

__all__ = [
    # torch reference (the oracle)
    "MeshlessGeometry", "mfmRates", "primitives", "conserved", "signalTimestep",
    "starState", "faceFlux", "robustFaceFlux",
    "conditionBeta", "slopeLimiter", "pairLimit",
    "kernelWeight", "kernelDerivative", "SUPPORTED_KERNELS",
]
if BACKEND == 'native':
    __all__ += ['MeshlessNative','MeshlessWarp','mfmMomentsNative','mfmGradientsNative','mfmLimiterNative','mfmFluxNative','mfmTimestepNative',
                'mfmClosureResidualNative','mfmClosureWeightsNative','mfmClosureMatvecNative','mfmCoarseStencilNative']
else:
    __all__ += ['MeshlessWarp','mfmMomentsWarp','mfmGradientsWarp','mfmLimiterWarp','mfmFluxWarp','mfmTimestepWarp',
                'faceVector','guardedFace','pairFace']
