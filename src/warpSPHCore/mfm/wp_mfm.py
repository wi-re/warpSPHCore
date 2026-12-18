"""MFM / MFV on the CSR neighbourhood: warp kernels (Hopkins 2015).

The same algebra as the pure-torch reference (``geometry.py``, ``limiters.py``,
``riemann.py``, ``scheme.py`` -- which stays the differentiable oracle these
kernels are tested against), but with no materialised pair list: every kernel
is *particle-centred* (one thread per particle ``i``), walks its row of the
CSR neighbour list (or the compact-hash grid cells) and evaluates the pair
algebra on the fly, accumulating into thread-local variables. Memory is O(N);
nothing scales with the number of pairs.

Passes (each a kernel in the canonical structured ABI, so adjacency and grid
traversal both work; ``r > max(h_i, h_j)`` pairs have no face and are skipped):

1. ``mfmMoments``    -- ``omega_i = sum_j W_ij``, ``Ehat_i = sum_j W_ij d_ij d_ij^T``
2. (torch, O(N))    -- ``Ehat^-1``, ``N_cond``, volumes ``1/omega``
3. ``mfmGradients``  -- matrix least-squares gradients of ``(rho, v, P)``
4. ``mfmLimiter``    -- Barth-Jespersen-type slope factors (App. B1-B3)
5. ``mfmClosure*``   -- residual ``sum_j A_ij`` and the matvec of the graph
                        Laplacian ``sum_j kappa_ij (p_i - p_j)`` for the closure
                        correction (CG itself runs on the torch side, O(N))
6. ``mfmFlux``       -- per pair: effective face (with closure correction),
                        limited reconstruction, half-step prediction, HLLC /
                        MFM / MFV flux; ``dQ_i += -/+ |A| F``
7. ``mfmTimestep``   -- signal-velocity CFL per particle

**Antisymmetry.** Both threads of a pair evaluate the *same* canonical pair
``(a, b) = (min, max)(i, j)`` with the same operand order, so the pair flux is
bitwise identical on both sides and mass, momentum and energy cancel exactly
(not just to the solver's mirror symmetry) at the price of evaluating each
Riemann problem twice.

Forward evaluation only (no adjoint / JVP); use the torch reference for
derivatives. Single particle set. Ideal gas. ``kernelProperties.calibrate
Normalization`` is not applied (the torch path does not either).
"""

import warp as wp
from typing import Any, Optional, Union
from warp.types import vector, matrix
import torch

from ..profiling import record_function
from ..type_config import *
from ..autograd import *
from ..dataTypes import *
from ..radiusSearch.grid_util import getIndexRangeLane, laneSum
from ..math import *
from ..kernels import *
from ..kernels.kernel import sphKernel_
from ..kernels.eval_kernel import eval_dkdq, eval_C_d
from ..util import *
from ..enumTypes import *

__all__ = ["mfmMomentsWarp", "mfmGradientsWarp", "mfmLimiterWarp", "mfmClosureResidualWarp",
           "mfmClosureMatvecWarp", "mfmClosureMatvecCSR", "mfmClosureWeightsWarp", "mfmFluxWarp", "mfmTimestepWarp", "mfmCoarseStencilWarp"]

from ._rate_options import checkedGamma, checkedOrder
from .vacuum import opensVacuum, vacuumContact, vacuumFaceFlux

_TINY = 1.0e-30            # (1e-300 underflows to 0 in float32)


# ---------------------------------------------------------------------------------------
# pair algebra (shared by the kernels)
# ---------------------------------------------------------------------------------------

@wp.func
def faceVector(d: Any, Wi: scalar_t, Wj: scalar_t, Vi: scalar_t, Vj: scalar_t, EinvI: Any, EinvJ: Any):
    """``A_ij = V_i W_ij(h_i) Ehat_i^-1 d + V_j W_ij(h_j) Ehat_j^-1 d`` with ``d = x_j - x_i``."""
    return (Vi * Wi) * matmul(EinvI, d) + (Vj * Wj) * matmul(EinvJ, d)


@wp.func
def kernelDerivativeValue(r: scalar_t, h: scalar_t, kernel: wp.int32, dim: wp.int32):
    """``dW/dr (r, h) = C_d k'(q) / h^(dim + 1)``."""
    q = r / h
    if q > scalar_t(1.0):
        return scalar_t(0.0)
    return eval_dkdq(q, dim, kernel) * eval_C_d(dim, kernel) / wp.pow(h, scalar_t(dim + 1))


@wp.func
def guardedFace(d: Any, Vi: scalar_t, Vj: scalar_t, EinvI: Any, EinvJ: Any, hi: scalar_t, hj: scalar_t,
                badI: wp.int32, badJ: wp.int32, kernel: wp.int32, dim: wp.int32, centred: wp.int32, areaCap: wp.int32):
    """The face vector of the pair (``d = x_j - x_i``) with GIZMO's guards (see ``geometry.py``): centred volume
    weights for large volume jumps, SPH-style fallback face where either matrix is ill-conditioned or
    ``A . d < 0``, optional geometric area cap."""
    tiny = scalar_t(_TINY)
    r = wp.length(d)
    Wi = sphKernel_(d, hi, kernel)
    Wj = sphKernel_(d, hj, kernel)
    wti = Vi
    wtj = Vj
    if centred != 0:
        if wp.abs(Vi - Vj) / wp.min(Vi, Vj) / scalar_t(dim) > scalar_t(1.25):
            den = Vi * Wi + Vj * Wj
            if den > scalar_t(0.0):
                wc = Vi * Vj * (Wi + Wj) / den
                wti = wc
                wtj = wc
    A = faceVector(d, Wi, Wj, wti, wtj, EinvI, EinvJ)
    bad = badI != 0 or badJ != 0 or wp.dot(A, d) < scalar_t(0.0)
    if not wp.isfinite(wp.length(A)):
        bad = True
    if bad:
        dWi = kernelDerivativeValue(r, hi, kernel, dim)
        dWj = kernelDerivativeValue(r, hj, kernel, dim)
        A = (-(wti * Vi * dWi + wtj * Vj * dWj) / wp.max(r, tiny)) * d
    if areaCap != 0:
        pi = scalar_t(3.141592653589793)
        ai = scalar_t(2.0)
        aj = scalar_t(2.0)
        if dim == 2:
            ai = scalar_t(2.0) * pi * wp.sqrt(Vi)
            aj = scalar_t(2.0) * pi * wp.sqrt(Vj)
        if dim == 3:
            ai = scalar_t(4.0) * pi * wp.pow(Vi, scalar_t(2.0 / 3.0))
            aj = scalar_t(4.0) * pi * wp.pow(Vj, scalar_t(2.0 / 3.0))
        Amax = wp.min(ai, aj)
        mag = wp.length(A)
        if mag > Amax:
            A = A * (Amax / mag)
    return A


@wp.func
def alphaScalar(phi: scalar_t, ngbHi: scalar_t, ngbLo: scalar_t, midHi: scalar_t, midLo: scalar_t, beta: scalar_t):
    """Eq. B2 for one component: ``min(1, beta min(up_ratio, dn_ratio))``."""
    tiny = scalar_t(_TINY)
    big = scalar_t(1.0e30)
    up = midHi - phi
    dn = phi - midLo
    rUp = big
    rDn = big
    if up > tiny:
        rUp = (ngbHi - phi) / up
    if dn > tiny:
        rDn = (phi - ngbLo) / dn
    return wp.min(scalar_t(1.0), beta * wp.min(rUp, rDn))


@wp.func
def _sgn(x: scalar_t):
    if x > scalar_t(0.0):
        return scalar_t(1.0)
    if x < scalar_t(0.0):
        return scalar_t(-1.0)
    return scalar_t(0.0)


@wp.func
def pairLimit(phiI: scalar_t, phiJ: scalar_t, phi0: scalar_t, frac: scalar_t, psi1: scalar_t, psi2: scalar_t):
    """Eq. B4: the limited face value seen from ``i``."""
    if phiI == phiJ:
        return phiI
    tiny = scalar_t(_TINY)
    dphi = wp.abs(phiI - phiJ)
    d1 = psi1 * dphi
    d2 = psi2 * dphi
    bar = phiI + frac * (phiJ - phiI)
    pmin = wp.min(phiI, phiJ)
    pmax = wp.max(phiI, phiJ)
    lo = pmin - d1
    if _sgn(lo) != _sgn(pmin):
        lo = pmin / (scalar_t(1.0) + d1 / wp.max(wp.abs(pmin), tiny))
    hi = pmax + d1
    if _sgn(hi) != _sgn(pmax):
        hi = pmax / (scalar_t(1.0) + d1 / wp.max(wp.abs(pmax), tiny))
    if phiI < phiJ:
        return wp.max(lo, wp.min(bar + d2, phi0))
    return wp.min(hi, wp.max(bar - d2, phi0))


@wp.func
def _speedsGaburov(uL: scalar_t, uR: scalar_t, aL: scalar_t, aR: scalar_t):
    # GIZMO's primary estimator (reimann.h): extremal wave speeds
    return wp.min(uL, uR) - wp.max(aL, aR), wp.max(uL, uR) + wp.max(aL, aR)


@wp.func
def _speedsRoe(rhoL: scalar_t, uL: scalar_t, vtL: Any, PL: scalar_t, aL: scalar_t,
               rhoR: scalar_t, uR: scalar_t, vtR: Any, PR: scalar_t, aR: scalar_t, gamma: scalar_t):
    R = wp.sqrt(rhoR / rhoL)
    EL = PL / (gamma - scalar_t(1.0)) + scalar_t(0.5) * rhoL * (uL * uL + wp.dot(vtL, vtL))
    ER = PR / (gamma - scalar_t(1.0)) + scalar_t(0.5) * rhoR * (uR * uR + wp.dot(vtR, vtR))
    HL = (EL + PL) / rhoL
    HR = (ER + PR) / rhoR
    ut = (uL + R * uR) / (scalar_t(1.0) + R)
    vtt = (vtL + R * vtR) / (scalar_t(1.0) + R)
    H = (HL + R * HR) / (scalar_t(1.0) + R)
    a2 = (gamma - scalar_t(1.0)) * (H - scalar_t(0.5) * (ut * ut + wp.dot(vtt, vtt)))
    at = wp.sqrt(wp.max(a2, scalar_t(0.0)))
    return wp.min(uL - aL, ut - at), wp.max(uR + aR, ut + at)


@wp.func
def _speedsPvrs(rhoL: scalar_t, uL: scalar_t, PL: scalar_t, aL: scalar_t,
                rhoR: scalar_t, uR: scalar_t, PR: scalar_t, aR: scalar_t, gamma: scalar_t):
    rbar = scalar_t(0.5) * (rhoL + rhoR)
    abar = scalar_t(0.5) * (aL + aR)
    pstar = wp.max(scalar_t(0.5) * (PL + PR) - scalar_t(0.5) * (uR - uL) * rbar * abar, scalar_t(0.0))
    qL = scalar_t(1.0)
    qR = scalar_t(1.0)
    if pstar > PL:
        qL = wp.sqrt(scalar_t(1.0) + (gamma + scalar_t(1.0)) / (scalar_t(2.0) * gamma) * (pstar / PL - scalar_t(1.0)))
    if pstar > PR:
        qR = wp.sqrt(scalar_t(1.0) + (gamma + scalar_t(1.0)) / (scalar_t(2.0) * gamma) * (pstar / PR - scalar_t(1.0)))
    return uL - aL * qL, uR + aR * qR


@wp.func
def _starFromSpeeds(SL: scalar_t, SR: scalar_t, rhoL: scalar_t, uL: scalar_t, PL: scalar_t,
                    rhoR: scalar_t, uR: scalar_t, PR: scalar_t):
    num = PR - PL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
    den = rhoL * (SL - uL) - rhoR * (SR - uR)
    Ss = num / den
    Ps = PL + rhoL * (SL - uL) * (Ss - uL)
    return Ss, Ps


@wp.func
def _okStar(Ss: scalar_t, Ps: scalar_t):
    return Ps > scalar_t(0.0) and wp.isfinite(Ps) and wp.isfinite(Ss)


@wp.func
def hllcStar(rhoL: scalar_t, uL: scalar_t, vtL: Any, PL: scalar_t,
             rhoR: scalar_t, uR: scalar_t, vtR: Any, PR: scalar_t, gamma: scalar_t):
    """``(S_L, S_R, S*, P*)`` with the Gaburov -> Roe -> PVRS -> Rusanov fallback chain (GIZMO)."""
    aL = wp.sqrt(gamma * PL / rhoL)
    aR = wp.sqrt(gamma * PR / rhoR)
    if opensVacuum(rhoL,uL,PL,rhoR,uR,PR,gamma,gamma):
        return uL-aL,uR+aR,vacuumContact(rhoL,uL,PL,rhoR,uR,PR,gamma,gamma),scalar_t(0.)
    SL, SR = _speedsGaburov(uL, uR, aL, aR)
    Ss, Ps = _starFromSpeeds(SL, SR, rhoL, uL, PL, rhoR, uR, PR)
    if not _okStar(Ss, Ps):
        SL, SR = _speedsRoe(rhoL, uL, vtL, PL, aL, rhoR, uR, vtR, PR, aR, gamma)
        Ss, Ps = _starFromSpeeds(SL, SR, rhoL, uL, PL, rhoR, uR, PR)
        if not _okStar(Ss, Ps):
            SL, SR = _speedsPvrs(rhoL, uL, PL, aL, rhoR, uR, PR, aR, gamma)
            Ss, Ps = _starFromSpeeds(SL, SR, rhoL, uL, PL, rhoR, uR, PR)
            if not _okStar(Ss, Ps):
                s = wp.max(wp.abs(uL) + aL, wp.abs(uR) + aR)
                SL = -s
                SR = s
                Ss, Ps = _starFromSpeeds(SL, SR, rhoL, uL, PL, rhoR, uR, PR)
    return SL, SR, Ss, Ps


@wp.func
def _hllcSide(rho: scalar_t, u: scalar_t, vt: Any, P: scalar_t, S: scalar_t, Ss: scalar_t, gamma: scalar_t, star: wp.bool):
    """Mass / normal-momentum / tangential-momentum / energy flux of one side (``star``: its star region)."""
    E = P / (gamma - scalar_t(1.0)) + scalar_t(0.5) * rho * (u * u + wp.dot(vt, vt))
    Fm = rho * u
    Fn = rho * u * u + P
    Ft = Fm * vt
    Fe = (E + P) * u
    if star:
        coef = rho * (S - u) / (S - Ss)
        Us_m = coef
        Us_n = coef * Ss
        Us_t = coef * vt
        Us_e = coef * (E / rho + (Ss - u) * (Ss + P / (rho * (S - u))))
        Fm = Fm + S * (Us_m - rho)
        Fn = Fn + S * (Us_n - rho * u)
        Ft = Ft + S * (Us_t - rho * vt)
        Fe = Fe + S * (Us_e - E)
    return Fm, Fn, Ft, Fe


@wp.func
def faceFluxPair(rhoL: scalar_t, uL: scalar_t, vtL: Any, PL: scalar_t,
                 rhoR: scalar_t, uR: scalar_t, vtR: Any, PR: scalar_t, gamma: scalar_t,
                 mode: wp.int32, normal: Any, vframe: Any):
    """Lab-frame flux per unit face area: ``(mass, momentum vector, energy)``."""
    if opensVacuum(rhoL,uL,PL,rhoR,uR,PR,gamma,gamma):
        return vacuumFaceFlux(rhoL,uL,vtL,PL,rhoR,uR,vtR,PR,gamma,mode,normal,vframe,gamma)
    SL, SR, Ss, Ps = hllcStar(rhoL, uL, vtL, PL, rhoR, uR, vtR, PR, gamma)
    vn = wp.dot(vframe, normal)
    if mode == 0:  # MFM: the face moves with the contact -> no mass flux
        return scalar_t(0.0), Ps * normal, Ps * (Ss + vn), Ss, Ps
    # MFV: full HLLC in the frame of the quadrature point, then de-boost (Eq. A8)
    Fm = scalar_t(0.0)
    Fn = scalar_t(0.0)
    Ft = vtL * scalar_t(0.0)
    Fe = scalar_t(0.0)
    if SL >= scalar_t(0.0):
        Fm, Fn, Ft, Fe = _hllcSide(rhoL, uL, vtL, PL, SL, Ss, gamma, False)
    elif Ss >= scalar_t(0.0):
        Fm, Fn, Ft, Fe = _hllcSide(rhoL, uL, vtL, PL, SL, Ss, gamma, True)
    elif SR > scalar_t(0.0):
        Fm, Fn, Ft, Fe = _hllcSide(rhoR, uR, vtR, PR, SR, Ss, gamma, True)
    else:
        Fm, Fn, Ft, Fe = _hllcSide(rhoR, uR, vtR, PR, SR, Ss, gamma, False)
    mom = Fn * normal + Ft
    momLab = mom + Fm * vframe
    eLab = Fe + wp.dot(vframe, mom) + scalar_t(0.5) * wp.dot(vframe, vframe) * Fm
    return Fm, momLab, eLab, Ss, Ps


# ---------------------------------------------------------------------------------------
# helpers shared by every kernel
# ---------------------------------------------------------------------------------------

def _dimOf(ctx, extras):
    return ctx.query.positions.shape[1]


def _vecDtype(ctx, extras):
    return vector(length=_dimOf(ctx, extras), dtype=scalar_t)


def _matDtype(ctx, extras):
    d = _dimOf(ctx, extras)
    return matrix(shape=(d, d), dtype=scalar_t)


# ---------------------------------------------------------------------------------------
# 1. moments: omega, Ehat, neighbour count
# ---------------------------------------------------------------------------------------

@wp.func
def mfmMoments_Func_i(
    i: wp.int32, iPtcl: Any, referenceState: Any, domainState: domainData, kernelProperties: kernelState,
    beginIndex: offset_t, numIndices: wp.int32, offsetArray: wp.array(dtype=index_t),  # type: ignore
    EZero: Any,
):
    omega = scalar_t(0.0)
    E = zero_like_warp(EZero)
    cnt = wp.int32(0)
    for n in range(numIndices):
        j = wp.int32(offsetArray[beginIndex + offset_t(n)])
        if j == i:
            continue
        jPtcl = getParticleData(referenceState, j)
        d = -computeDistanceVec(iPtcl.position, jPtcl.position, domainState)
        r = wp.length(d)
        if r > wp.max(iPtcl.support, jPtcl.support):
            continue
        W = sphKernel_(d, iPtcl.support, kernelProperties.kernelFunction)
        omega += W
        E += W * wp.outer(d, d)
        if W > scalar_t(0.0):
            cnt += 1
    return omega, E, cnt


@wp.func
def kernel_self(iPtcl: Any, kernelProperties: kernelState):
    """``W(0, h_i)``."""
    z = iPtcl.position * scalar_t(0.0)
    return sphKernel_(z, iPtcl.support, kernelProperties.kernelFunction)


def _makeMomentsKernel(tiled: bool):
    @wp.kernel(name="mfmMoments_KernelTiled" if tiled else "mfmMoments_Kernel", enable_backward=False)
    def mfmMoments_Kernel(
        queryState: Any, referenceState: Any, domainState: domainData,
        useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
        correctionData: Any, kernelProperties: kernelState,
        # canonical ABI prefix -- do not change

        rowStart: wp.int32,
        output_omega: wp.array(dtype=scalar_t),  # type: ignore
        output_E: wp.array(dtype=Any),  # type: ignore
        output_count: wp.array(dtype=wp.int32),
    ):
        lane = wp.int32(0)
        lanes = wp.int32(1)
        if wp.static(tiled):
            i, lane = wp.tid()
            lanes = wp.block_dim()
        else:
            i = wp.tid()
        if i >= queryState.positions.shape[0]:
            return
        iPtcl = getParticleData(queryState, i)
        omega = scalar_t(0.0)
        if lane == 0:
            omega = kernel_self(iPtcl, kernelProperties)
        E = zero_like_warp(output_E[i])
        cnt = wp.int32(0)
        numOffsets = gridState.numOffsets if not useAdjacency else 1
        for o in range(numOffsets):
            beginIndex, numIndices = getIndexRangeLane(i, o, lane, lanes, useAdjacency, adjacencyState, gridState, queryState, domainState)
            if beginIndex < 0:
                continue
            w, e, c = mfmMoments_Func_i(
                i + rowStart, iPtcl, referenceState, domainState, kernelProperties, beginIndex, numIndices,
                adjacencyState.neighborList if useAdjacency else gridState.sortIndex, E)
            omega += w
            E += e
            cnt += c
        if wp.static(tiled):
            omega = laneSum(omega)
            E = laneSum(E)
            cnt = laneSum(cnt)
        if lane != 0:
            return
        output_omega[i] = omega
        output_E[i] = E
        output_count[i] = cnt + 1


    return mfmMoments_Kernel


mfmMoments_Kernel = _makeMomentsKernel(False)
mfmMoments_KernelTiled = _makeMomentsKernel(True)

_MOMENTS_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmMoments_Kernel,
    tiledKernel=mfmMoments_KernelTiled,
    defaultNeighborLanes=1,
    outputs=(OutputSpec(dtype=scalar_t), OutputSpec(dtype=_matDtype), OutputSpec(dtype=wp.int32)),
    extras=(ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)


# ---------------------------------------------------------------------------------------
# 2. matrix gradients of (rho, v, P)
# ---------------------------------------------------------------------------------------

@wp.func
def mfmGradients_Func_i(
    i: wp.int32, iPtcl: Any, referenceState: Any, domainState: domainData, kernelProperties: kernelState,
    beginIndex: offset_t, numIndices: wp.int32, offsetArray: wp.array(dtype=index_t),  # type: ignore
    rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
    sRhoZero: Any, sVelZero: Any,
):
    sRho = zero_like_warp(sRhoZero)
    sVel = zero_like_warp(sVelZero)
    sP = zero_like_warp(sRhoZero)
    for n in range(numIndices):
        j = wp.int32(offsetArray[beginIndex + offset_t(n)])
        if j == i:
            continue
        jPtcl = getParticleData(referenceState, j)
        d = -computeDistanceVec(iPtcl.position, jPtcl.position, domainState)
        r = wp.length(d)
        if r > wp.max(iPtcl.support, jPtcl.support):
            continue
        W = sphKernel_(d, iPtcl.support, kernelProperties.kernelFunction)
        if W > scalar_t(0.0):
            sRho += W * (rho[j] - rho[i]) * d
            sVel += W * wp.outer(vel[j] - vel[i], d)
            sP += W * (pres[j] - pres[i]) * d
    return sRho, sVel, sP


def _makeGradientsKernel(tiled: bool):
    @wp.kernel(name="mfmGradients_KernelTiled" if tiled else "mfmGradients_Kernel", enable_backward=False)
    def mfmGradients_Kernel(
        queryState: Any, referenceState: Any, domainState: domainData,
        useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
        correctionData: Any, kernelProperties: kernelState,
        # canonical ABI prefix -- do not change

        rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
        Einv: wp.array(dtype=Any), deficient: wp.array(dtype=wp.int32),  # type: ignore

        rowStart: wp.int32,
        output_gRho: wp.array(dtype=Any), output_gVel: wp.array(dtype=Any), output_gP: wp.array(dtype=Any),  # type: ignore
    ):
        lane = wp.int32(0)
        lanes = wp.int32(1)
        if wp.static(tiled):
            i, lane = wp.tid()
            lanes = wp.block_dim()
        else:
            i = wp.tid()
        if i >= queryState.positions.shape[0]:
            return
        gi = i + rowStart
        iPtcl = getParticleData(queryState, i)
        sRho = zero_like_warp(output_gRho[i])
        sVel = zero_like_warp(output_gVel[i])
        sP = zero_like_warp(output_gP[i])
        numOffsets = gridState.numOffsets if not useAdjacency else 1
        for o in range(numOffsets):
            beginIndex, numIndices = getIndexRangeLane(i, o, lane, lanes, useAdjacency, adjacencyState, gridState, queryState, domainState)
            if beginIndex < 0:
                continue
            a, b, c = mfmGradients_Func_i(
                gi, iPtcl, referenceState, domainState, kernelProperties, beginIndex, numIndices,
                adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
                rho, vel, pres, sRho, sVel)
            sRho += a
            sVel += b
            sP += c
        if wp.static(tiled):
            sRho = laneSum(sRho)
            sVel = laneSum(sVel)
            sP = laneSum(sP)
        if lane != 0:
            return
        if deficient[gi] != 0:
            output_gRho[i] = zero_like_warp(sRho)
            output_gVel[i] = zero_like_warp(sVel)
            output_gP[i] = zero_like_warp(sP)
        else:
            Ei = Einv[gi]
            output_gRho[i] = matmul(Ei, sRho)
            output_gVel[i] = sVel * Ei            # S[a, k] Einv[k, b]; Einv is symmetric
            output_gP[i] = matmul(Ei, sP)
    return mfmGradients_Kernel


mfmGradients_Kernel = _makeGradientsKernel(False)
mfmGradients_KernelTiled = _makeGradientsKernel(True)

_GRADIENTS_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmGradients_Kernel,
    tiledKernel=mfmGradients_KernelTiled,
    defaultNeighborLanes=1,
    chunkedNeighborLanes=32,
    outputs=(OutputSpec(dtype=_vecDtype), OutputSpec(dtype=_matDtype), OutputSpec(dtype=_vecDtype)),
    extras=(ExtraSpec("rho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("vel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("pres", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("Einv", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("deficient", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)


# ---------------------------------------------------------------------------------------
# 3. slope limiter factors
# ---------------------------------------------------------------------------------------

@wp.func
def mfmLimiter_Func_i(
    i: wp.int32, iPtcl: Any, referenceState: Any, domainState: domainData, kernelProperties: kernelState,
    beginIndex: offset_t, numIndices: wp.int32, offsetArray: wp.array(dtype=index_t),  # type: ignore
    rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
    gRho: wp.array(dtype=Any), gVel: wp.array(dtype=Any), gP: wp.array(dtype=Any),  # type: ignore
    nbHiRho: scalar_t, nbLoRho: scalar_t, mdHiRho: scalar_t, mdLoRho: scalar_t,
    nbHiP: scalar_t, nbLoP: scalar_t, mdHiP: scalar_t, mdLoP: scalar_t,
    nbHiV: Any, nbLoV: Any, mdHiV: Any, mdLoV: Any,
):
    for n in range(numIndices):
        j = wp.int32(offsetArray[beginIndex + offset_t(n)])
        if j == i:
            continue
        jPtcl = getParticleData(referenceState, j)
        d = -computeDistanceVec(iPtcl.position, jPtcl.position, domainState)
        r = wp.length(d)
        if r > wp.max(iPtcl.support, jPtcl.support):
            continue
        frac = iPtcl.support / (iPtcl.support + jPtcl.support)
        disp = frac * d
        nbHiRho = wp.max(nbHiRho, rho[j])
        nbLoRho = wp.min(nbLoRho, rho[j])
        nbHiP = wp.max(nbHiP, pres[j])
        nbLoP = wp.min(nbLoP, pres[j])
        mR = rho[i] + wp.dot(gRho[i], disp)
        mP = pres[i] + wp.dot(gP[i], disp)
        mdHiRho = wp.max(mdHiRho, mR)
        mdLoRho = wp.min(mdLoRho, mR)
        mdHiP = wp.max(mdHiP, mP)
        mdLoP = wp.min(mdLoP, mP)
        vj = vel[j]
        mV = vel[i] + matmul(gVel[i], disp)
        for c in range(nbHiV.length):
            nbHiV[c] = wp.max(nbHiV[c], vj[c])
            nbLoV[c] = wp.min(nbLoV[c], vj[c])
            mdHiV[c] = wp.max(mdHiV[c], mV[c])
            mdLoV[c] = wp.min(mdLoV[c], mV[c])
    return nbHiRho, nbLoRho, mdHiRho, mdLoRho, nbHiP, nbLoP, mdHiP, mdLoP, nbHiV, nbLoV, mdHiV, mdLoV


def _makeLimiterKernel(tiled: bool):
    @wp.kernel(name="mfmLimiter_KernelTiled" if tiled else "mfmLimiter_Kernel", enable_backward=False)
    def mfmLimiter_Kernel(
        queryState: Any, referenceState: Any, domainState: domainData,
        useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
        correctionData: Any, kernelProperties: kernelState,
        # canonical ABI prefix -- do not change

        rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
        gRho: wp.array(dtype=Any), gVel: wp.array(dtype=Any), gP: wp.array(dtype=Any),  # type: ignore
        beta: wp.array(dtype=scalar_t),

        rowStart: wp.int32,
        output_aRho: wp.array(dtype=scalar_t), output_aVel: wp.array(dtype=Any), output_aP: wp.array(dtype=scalar_t),  # type: ignore
    ):
        lane = wp.int32(0)
        lanes = wp.int32(1)
        if wp.static(tiled):
            i, lane = wp.tid()
            lanes = wp.block_dim()
        else:
            i = wp.tid()
        if i >= queryState.positions.shape[0]:
            return
        gi = i + rowStart
        iPtcl = getParticleData(queryState, i)
        vi = vel[gi]
        nbHiRho = rho[gi]
        nbLoRho = rho[gi]
        mdHiRho = rho[gi]
        mdLoRho = rho[gi]
        nbHiP = pres[gi]
        nbLoP = pres[gi]
        mdHiP = pres[gi]
        mdLoP = pres[gi]
        nbHiV = vi
        nbLoV = vi
        mdHiV = vi
        mdLoV = vi
        numOffsets = gridState.numOffsets if not useAdjacency else 1
        for o in range(numOffsets):
            beginIndex, numIndices = getIndexRangeLane(i, o, lane, lanes, useAdjacency, adjacencyState, gridState, queryState, domainState)
            if beginIndex < 0:
                continue
            nbHiRho, nbLoRho, mdHiRho, mdLoRho, nbHiP, nbLoP, mdHiP, mdLoP, nbHiV, nbLoV, mdHiV, mdLoV = mfmLimiter_Func_i(
                gi, iPtcl, referenceState, domainState, kernelProperties, beginIndex, numIndices,
                adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
                rho, vel, pres, gRho, gVel, gP,
                nbHiRho, nbLoRho, mdHiRho, mdLoRho, nbHiP, nbLoP, mdHiP, mdLoP, nbHiV, nbLoV, mdHiV, mdLoV)
        if wp.static(tiled):
            nbHiRho = wp.tile_max(wp.tile(nbHiRho, preserve_type=True))[0]
            nbLoRho = wp.tile_min(wp.tile(nbLoRho, preserve_type=True))[0]
            mdHiRho = wp.tile_max(wp.tile(mdHiRho, preserve_type=True))[0]
            mdLoRho = wp.tile_min(wp.tile(mdLoRho, preserve_type=True))[0]
            nbHiP = wp.tile_max(wp.tile(nbHiP, preserve_type=True))[0]
            nbLoP = wp.tile_min(wp.tile(nbLoP, preserve_type=True))[0]
            mdHiP = wp.tile_max(wp.tile(mdHiP, preserve_type=True))[0]
            mdLoP = wp.tile_min(wp.tile(mdLoP, preserve_type=True))[0]
            for axis in range(vi.length):
                nbHiV[axis] = wp.tile_max(wp.tile(nbHiV[axis], preserve_type=True))[0]
                nbLoV[axis] = wp.tile_min(wp.tile(nbLoV[axis], preserve_type=True))[0]
                mdHiV[axis] = wp.tile_max(wp.tile(mdHiV[axis], preserve_type=True))[0]
                mdLoV[axis] = wp.tile_min(wp.tile(mdLoV[axis], preserve_type=True))[0]
        if lane != 0:
            return
        b = beta[gi]
        output_aRho[i] = alphaScalar(rho[gi], nbHiRho, nbLoRho, mdHiRho, mdLoRho, b)
        output_aP[i] = alphaScalar(pres[gi], nbHiP, nbLoP, mdHiP, mdLoP, b)
        aV = zero_like_warp(vi)
        for c in range(vi.length):
            aV[c] = alphaScalar(vi[c], nbHiV[c], nbLoV[c], mdHiV[c], mdLoV[c], b)
        output_aVel[i] = aV
    return mfmLimiter_Kernel


mfmLimiter_Kernel = _makeLimiterKernel(False)
mfmLimiter_KernelTiled = _makeLimiterKernel(True)

_LIMITER_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmLimiter_Kernel,
    tiledKernel=mfmLimiter_KernelTiled,
    defaultNeighborLanes=1,
    chunkedNeighborLanes=32,
    outputs=(OutputSpec(dtype=scalar_t), OutputSpec(dtype=_vecDtype), OutputSpec(dtype=scalar_t)),
    extras=(ExtraSpec("rho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("vel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("pres", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("gRho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("gVel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("gP", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("beta", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)


# ---------------------------------------------------------------------------------------
# 4. closure: residual sum_j A_ij and the Laplacian matvec (CG runs on the torch side)
# ---------------------------------------------------------------------------------------

@wp.func
def pairFace(i: wp.int32, j: wp.int32, iPtcl: Any, jPtcl: Any, domainState: domainData, kernelProperties: kernelState,
             vol: wp.array(dtype=scalar_t), Einv: wp.array(dtype=Any), condBad: wp.array(dtype=wp.int32),  # type: ignore
             centred: wp.int32, areaCap: wp.int32):
    """Guarded ``A_ij`` from the point of view of ``i`` (``d = x_j - x_i``)."""
    d = -computeDistanceVec(iPtcl.position, jPtcl.position, domainState)
    return guardedFace(d, vol[i], vol[j], Einv[i], Einv[j], iPtcl.support, jPtcl.support, condBad[i], condBad[j],
                       kernelProperties.kernelFunction, domainState.dim, centred, areaCap)


@wp.kernel(enable_backward=False)
def mfmClosureResidual_Kernel(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    # canonical ABI prefix -- do not change

    vol: wp.array(dtype=scalar_t), Einv: wp.array(dtype=Any), condBad: wp.array(dtype=wp.int32),  # type: ignore
    centred: wp.int32, areaCap: wp.int32,

    rowStart: wp.int32,
    output_a: wp.array(dtype=Any), output_a2: wp.array(dtype=scalar_t),  # type: ignore
):
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    gi = i + rowStart
    iPtcl = getParticleData(queryState, i)
    acc = zero_like_warp(output_a[i])
    acc2 = scalar_t(0.0)
    numOffsets = gridState.numOffsets if not useAdjacency else 1
    for o in range(numOffsets):
        beginIndex, numIndices = getIndexRangeLane(i, o, 0, 1, useAdjacency, adjacencyState, gridState, queryState, domainState)
        if beginIndex < 0:
            continue
        offsetArray = adjacencyState.neighborList if useAdjacency else gridState.sortIndex
        for n in range(numIndices):
            j = wp.int32(offsetArray[beginIndex + offset_t(n)])
            if j == gi:
                continue
            jPtcl = getParticleData(referenceState, j)
            if wp.length(computeDistanceVec(iPtcl.position, jPtcl.position, domainState)) > wp.max(iPtcl.support, jPtcl.support):
                continue
            Aij = pairFace(gi, j, iPtcl, jPtcl, domainState, kernelProperties, vol, Einv, condBad, centred, areaCap)
            acc += Aij
            acc2 += wp.dot(Aij, Aij)
    output_a[i] = acc
    output_a2[i] = acc2


@wp.kernel(enable_backward=False)
def mfmClosureWeights_Kernel(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    # canonical ABI prefix -- do not change

    vol: wp.array(dtype=scalar_t), Einv: wp.array(dtype=Any), condBad: wp.array(dtype=wp.int32),  # type: ignore
    centred: wp.int32, areaCap: wp.int32, power: scalar_t,

    rowStart: wp.int32,
    output_kappa: wp.array(dtype=scalar_t),  # type: ignore
):
    """``kappa = |A_ij|^power`` for every entry of the CSR neighbour list (zero for self and out-of-face pairs).
    One float per directed pair: the closure solve applies the graph Laplacian dozens of times and the face
    algebra is too expensive to redo each time. Adjacency traversal only."""
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    gi = i + rowStart
    iPtcl = getParticleData(queryState, i)
    beginIndex = adjacencyState.neighborOffsets[i]
    numIndices = adjacencyState.numNeighbors[i]
    for n in range(numIndices):
        j = wp.int32(adjacencyState.neighborList[beginIndex + offset_t(n)])
        k = scalar_t(0.0)
        if j != gi:
            jPtcl = getParticleData(referenceState, j)
            if wp.length(computeDistanceVec(iPtcl.position, jPtcl.position, domainState)) <= wp.max(iPtcl.support, jPtcl.support):
                A = pairFace(gi, j, iPtcl, jPtcl, domainState, kernelProperties, vol, Einv, condBad, centred, areaCap)
                k = wp.pow(wp.length(A), power)
        output_kappa[beginIndex + offset_t(n)] = k


@wp.kernel(enable_backward=False)
def mfmClosureMatvec_Kernel(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    # canonical ABI prefix -- do not change

    kappa: wp.array(dtype=scalar_t), p: wp.array(dtype=Any),  # type: ignore

    rowStart: wp.int32,
    output_y: wp.array(dtype=Any), output_diag: wp.array(dtype=scalar_t),  # type: ignore
):
    """``y_i = sum_j kappa_ij (p_i - p_j)`` from the cached weights; also the diagonal ``sum_j kappa_ij``
    (the Jacobi preconditioner / multigrid smoother of the closure solve)."""
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    gi = i + rowStart
    beginIndex = adjacencyState.neighborOffsets[i]
    numIndices = adjacencyState.numNeighbors[i]
    acc = zero_like_warp(output_y[i])
    diag = scalar_t(0.0)
    pi = p[gi]
    for n in range(numIndices):
        k = kappa[beginIndex + offset_t(n)]
        if k > scalar_t(0.0):
            j = wp.int32(adjacencyState.neighborList[beginIndex + offset_t(n)])
            acc += k * (pi - p[j])
            diag += k
    output_y[i] = acc
    output_diag[i] = diag


from .wp_closure import mfmClosureMatvecCSR  # noqa: E402  (its own warp module: see wp_closure.py)


_CLOSURE_RES_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmClosureResidual_Kernel, outputs=(OutputSpec(dtype=_vecDtype), OutputSpec(dtype=scalar_t)),
    extras=(ExtraSpec("vol", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("Einv", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("condBad", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("centred", ExtraKind.SCALAR), ExtraSpec("areaCap", ExtraKind.SCALAR), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)
_CLOSURE_MV_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmClosureMatvec_Kernel, outputs=(OutputSpec(dtype=_vecDtype), OutputSpec(dtype=scalar_t)),
    extras=(ExtraSpec("kappa", ExtraKind.CHUNK_TENSOR, RowRole.CHUNK), ExtraSpec("p", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)
_CLOSURE_W_SPEC = OperatorSpec(
    kernel=mfmClosureWeights_Kernel,
    outputs=(OutputSpec(dtype=scalar_t, shape=lambda ctx, extras: ctx.adjacency.paddedJ.shape[0]),),
    extras=(ExtraSpec("vol", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("Einv", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("condBad", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("centred", ExtraKind.SCALAR), ExtraSpec("areaCap", ExtraKind.SCALAR), ExtraSpec("power", ExtraKind.SCALAR), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
    numThreads=lambda ctx, extras: ctx.query.positions.shape[0],
)


# ---------------------------------------------------------------------------------------
# 5. the flux pass
# ---------------------------------------------------------------------------------------

@wp.func
def sideTimeDerivative(rho: scalar_t, vBoost: Any, pres: scalar_t, gRho: Any, gVel: Any, gP: Any, gamma: scalar_t):
    """Eq. A4 for one particle's (limited) gradients; ``vBoost`` the lab-frame velocity (the
    half-step prediction is lab-frame, as in GIZMO)."""
    divV = scalar_t(0.0)
    for c in range(vBoost.length):
        divV += gVel[c, c]
    dRho = -(wp.dot(vBoost, gRho) + rho * divV)
    dV = -(matmul(gVel, vBoost) + gP / rho)
    dP = -(wp.dot(vBoost, gP) + gamma * pres * divV)
    return dRho, dV, dP


@wp.func
def reconstructSide(
    rhoS: scalar_t, vS: Any, pS: scalar_t, rhoO: scalar_t, vO: Any, pO: scalar_t,
    gRho: Any, gVel: Any, gP: Any, aRho: scalar_t, aVel: Any, aP: scalar_t,
    disp: Any, frac: scalar_t, vframe: Any, dt: scalar_t, gamma: scalar_t, order: wp.int32,
    psi1: scalar_t, psi2: scalar_t, vdt: wp.int32,
):
    """Face state of one side: limited linear reconstruction (lab frame), pairwise limiter,
    half-step prediction (lab frame, as in GIZMO), then the boost. Returns the boosted
    ``(rho, v, P)``."""
    rhoF = rhoS
    vF = vS
    pF = pS
    if order >= 2:
        rhoF = pairLimit(rhoS, rhoO, rhoS + aRho * wp.dot(gRho, disp), frac, psi1, psi2)
        pF = pairLimit(pS, pO, pS + aP * wp.dot(gP, disp), frac, psi1, psi2)
        lin = matmul(gVel, disp)
        for c in range(vS.length):
            vF[c] = pairLimit(vS[c], vO[c], vS[c] + aVel[c] * lin[c], frac, psi1, psi2)
    vF = vF - vframe
    if order >= 2 and dt > scalar_t(0.0):
        # GIZMO predicts the lab-frame particle state with the fixed-point time derivative and
        # boosts the predicted state to the face frame (the face-frame PDE would add the
        # face-advection term vframe . grad W, an O(h) difference in the face state)
        gVelL = gVel * scalar_t(0.0)
        for c in range(vS.length):
            for k in range(vS.length):
                gVelL[c, k] = aVel[c] * gVel[c, k]
        dR, dV, dPp = sideTimeDerivative(rhoS, vS, pS, aRho * gRho, gVelL, aP * gP, gamma)
        half = scalar_t(0.5) * dt
        rP = rhoF + half * dR
        pP = pF + half * dPp
        if rP > scalar_t(0.0) and pP > scalar_t(0.0):
            rhoF = rP
            pF = pP
            vF = vF + half * dV
    return rhoF, vF, pF


@wp.func
def mfmFlux_Func_i(
    i: wp.int32, iPtcl: Any, referenceState: Any, domainState: domainData, kernelProperties: kernelState,
    beginIndex: offset_t, numIndices: wp.int32, offsetArray: wp.array(dtype=index_t),  # type: ignore
    rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
    gRho: wp.array(dtype=Any), gVel: wp.array(dtype=Any), gP: wp.array(dtype=Any),  # type: ignore
    aRho: wp.array(dtype=scalar_t), aVel: wp.array(dtype=Any), aP: wp.array(dtype=scalar_t),  # type: ignore
    vol: wp.array(dtype=scalar_t), Einv: wp.array(dtype=Any), lam: wp.array(dtype=Any), condBad: wp.array(dtype=wp.int32),  # type: ignore
    gamma: scalar_t, dt: scalar_t, mode: wp.int32, order: wp.int32, psi1: scalar_t, psi2: scalar_t,
    power: scalar_t, timeCentred: wp.int32, centred: wp.int32, areaCap: wp.int32, retry: wp.int32, massLimit: scalar_t,
    faceGuard: wp.int32, closureCap: scalar_t,
    dmIn: scalar_t, dpIn: Any, deIn: scalar_t,
):
    dm = dmIn
    dp = dpIn   # carry momentum across grid cells, like mass and energy
    de = deIn
    for n in range(numIndices):
        j = wp.int32(offsetArray[beginIndex + offset_t(n)])
        if j == i:
            continue
        # canonical pair (a, b), a < b: both threads of the pair compute the identical flux
        a = wp.min(i, j)
        b = wp.max(i, j)
        aPtcl = getParticleData(referenceState, a)
        bPtcl = getParticleData(referenceState, b)
        d = -computeDistanceVec(aPtcl.position, bPtcl.position, domainState)        # x_b - x_a
        r = wp.length(d)
        if r > wp.max(aPtcl.support, bPtcl.support):
            continue
        A0 = guardedFace(d, vol[a], vol[b], Einv[a], Einv[b], aPtcl.support, bPtcl.support, condBad[a], condBad[b],
                         kernelProperties.kernelFunction, domainState.dim, centred, areaCap)
        kappa = wp.pow(wp.length(A0), power)
        dlam = lam[b] - lam[a]
        if closureCap > scalar_t(0.0):
            # bounded closure (E2 wave 2 D): the potential difference of a face enters through the vector clip
            # to magnitude `closureCap` -- odd and symmetric (A_ab = -A_ba), so the correction can never reverse
            # or out-weigh the face (|A' - A_g| <= cap |A_g| for power 1); the solve uses the same clip
            dmag = wp.length(dlam)
            if dmag > closureCap:
                dlam = dlam * (closureCap / dmag)
        A = A0 + kappa * dlam
        if faceGuard != 0:
            # EXPERIMENTAL (E2 wave 2 D, default off): the corrected face may point backwards
            # (A . d < 0), which turns the pair pressure into an attraction. 1: drop the
            # correction on such a pair; 2: scale it to the largest s in [0, 1] that keeps
            # A . d >= 0.25 A0 . d.
            ad0 = wp.dot(A0, d)
            adc = wp.dot(A, d)
            if faceGuard == 1:
                if adc <= scalar_t(0.0):
                    A = A0
            elif faceGuard >= 3:
                # 3 / 4: cap |A' - A_g| at 0.5 / 0.25 of |A_g|: the correction can neither reverse
                # nor strongly amplify the face (A'.A_g >= (1 - c) |A_g|^2 > 0)
                cap = scalar_t(0.5)
                if faceGuard == 4:
                    cap = scalar_t(0.25)
                corrv = A - A0
                cm = wp.length(corrv)
                lim = cap * wp.length(A0)
                if cm > lim:
                    A = A0 + corrv * (lim / cm)
            else:
                floor = scalar_t(0.25) * ad0
                if adc < floor:
                    corr = adc - ad0
                    sc = scalar_t(0.0)
                    if corr < scalar_t(0.0):
                        sc = wp.max(scalar_t(0.0), (floor - ad0) / corr)
                    A = A0 + sc * (A - A0)
        Amag = wp.length(A)
        if Amag <= scalar_t(0.0):
            continue
        nrm = A / Amag

        frac = aPtcl.support / (aPtcl.support + bPtcl.support)
        va = vel[a]
        vb = vel[b]
        # face (quadrature point) velocity from the half-step particle velocities (Eq. 21)
        vha = va
        vhb = vb
        if order >= 2 and dt > scalar_t(0.0) and timeCentred != 0:
            gvl_a = gVel[a] * scalar_t(0.0)
            gvl_b = gVel[b] * scalar_t(0.0)
            for c in range(va.length):
                for k in range(va.length):
                    gvl_a[c, k] = aVel[a][c] * gVel[a][c, k]
                    gvl_b[c, k] = aVel[b][c] * gVel[b][c, k]
            _r1, dva, _p1 = sideTimeDerivative(rho[a], va, pres[a], aRho[a] * gRho[a], gvl_a, aP[a] * gP[a], gamma)
            _r2, dvb, _p2 = sideTimeDerivative(rho[b], vb, pres[b], aRho[b] * gRho[b], gvl_b, aP[b] * gP[b], gamma)
            vha = va + scalar_t(0.5) * dt * dva
            vhb = vb + scalar_t(0.5) * dt * dvb
        # the face frame is time-centred in both modes (GIZMO's per-direction MFV bias averages
        # over the two directions to this frame in the equal-timestep limit; a shared biased
        # frame is only first order)
        vframe = vha + frac * (vhb - vha)

        rL, vL, pL = reconstructSide(
            rho[a], va, pres[a], rho[b], vb, pres[b], gRho[a], gVel[a], gP[a], aRho[a], aVel[a], aP[a],
            frac * d, frac, vframe, dt, gamma, order, psi1, psi2, timeCentred)
        rR, vR, pR = reconstructSide(
            rho[b], vb, pres[b], rho[a], va, pres[a], gRho[b], gVel[b], gP[b], aRho[b], aVel[b], aP[b],
            -(scalar_t(1.0) - frac) * d, scalar_t(1.0) - frac, vframe, dt, gamma, order, psi1, psi2, timeCentred)
        rL = wp.max(rL, scalar_t(_TINY))
        rR = wp.max(rR, scalar_t(_TINY))
        pL = wp.max(pL, scalar_t(_TINY))
        pR = wp.max(pR, scalar_t(_TINY))
        uL = wp.dot(vL, nrm)
        uR = wp.dot(vR, nrm)
        vtL = vL - uL * nrm
        vtR = vR - uR * nrm
        Fm, Fp, Fe, Ss, Ps = faceFluxPair(rL, uL, vtL, pL, rR, uR, vtR, pR, gamma, mode, nrm, vframe)
        if retry != 0:
            # GIZMO's failure handling: invalid star pressure -> first-order states -> zero velocity jump
            s1 = wp.max(scalar_t(0.0), -wp.dot(vb - va, d) / wp.max(r, scalar_t(_TINY)))
            s2 = wp.max(scalar_t(0.0), wp.dot(va - vb, nrm))
            v2 = wp.max(s1, s2)
            v2 = v2 * v2
            limit = scalar_t(1.1) * wp.max(pres[a] + rho[a] * v2, pres[b] + rho[b] * v2)
            if mode == 1:
                limit = limit * scalar_t(2.0)
            ok = (Ps > scalar_t(0.0) or (Ps == scalar_t(0.0) and opensVacuum(rL,uL,pL,rR,uR,pR,gamma,gamma))) and wp.isfinite(Ps) and wp.isfinite(Ss) and Ps <= scalar_t(1.4) * limit and wp.isfinite(Fm) and wp.isfinite(Fe)
            if not ok:
                vL1 = va - vframe
                vR1 = vb - vframe
                uL1 = wp.dot(vL1, nrm)
                uR1 = wp.dot(vR1, nrm)
                r1L = wp.max(rho[a], scalar_t(_TINY))
                r1R = wp.max(rho[b], scalar_t(_TINY))
                p1L = wp.max(pres[a], scalar_t(_TINY))
                p1R = wp.max(pres[b], scalar_t(_TINY))
                Fm, Fp, Fe, Ss, Ps = faceFluxPair(r1L, uL1, vL1 - uL1 * nrm, p1L, r1R, uR1, vR1 - uR1 * nrm, p1R,
                                                  gamma, mode, nrm, vframe)
                ok2 = (Ps > scalar_t(0.0) or (Ps == scalar_t(0.0) and opensVacuum(r1L,uL1,p1L,r1R,uR1,p1R,gamma,gamma))) and wp.isfinite(Ps) and wp.isfinite(Ss) and wp.isfinite(Fm) and wp.isfinite(Fe)
                if not ok2:
                    zero = scalar_t(0.0)
                    Fm, Fp, Fe, Ss, Ps = faceFluxPair(r1L, zero, vL1 * zero, p1L, r1R, zero, vR1 * zero, p1R,
                                                      gamma, mode, nrm, vframe)
        if mode == 1 and massLimit > scalar_t(0.0) and dt > scalar_t(0.0):
            # GIZMO: a pair moves at most massLimit of the donor's mass per step (mass update only)
            dmass = Amag * Fm * dt
            cap = massLimit * rho[a] * vol[a]
            if dmass < scalar_t(0.0):
                cap = massLimit * rho[b] * vol[b]
            Fm = wp.max(wp.min(dmass, cap), -cap) / (Amag * dt)
        # dQ_a -= |A| F, dQ_b += |A| F
        sgn = scalar_t(1.0)
        if i == a:
            sgn = scalar_t(-1.0)
        dm += sgn * Amag * Fm
        dp += sgn * Amag * Fp
        de += sgn * Amag * Fe
    return dm, dp, de


def _makeFluxKernel(tiled: bool):
    @wp.kernel(name="mfmFlux_KernelTiled" if tiled else "mfmFlux_Kernel", enable_backward=False)
    def mfmFlux_Kernel(
        queryState: Any, referenceState: Any, domainState: domainData,
        useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
        correctionData: Any, kernelProperties: kernelState,
        # canonical ABI prefix -- do not change

        rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
        gRho: wp.array(dtype=Any), gVel: wp.array(dtype=Any), gP: wp.array(dtype=Any),  # type: ignore
        aRho: wp.array(dtype=scalar_t), aVel: wp.array(dtype=Any), aP: wp.array(dtype=scalar_t),  # type: ignore
        vol: wp.array(dtype=scalar_t), Einv: wp.array(dtype=Any), lam: wp.array(dtype=Any), condBad: wp.array(dtype=wp.int32),  # type: ignore
        gamma: scalar_t, dt: scalar_t, mode: wp.int32, order: wp.int32, psi1: scalar_t, psi2: scalar_t,
        power: scalar_t, timeCentred: wp.int32, centred: wp.int32, areaCap: wp.int32, retry: wp.int32, massLimit: scalar_t,
        faceGuard: wp.int32, closureCap: scalar_t,

        rowStart: wp.int32,
        output_dm: wp.array(dtype=scalar_t), output_dp: wp.array(dtype=Any), output_de: wp.array(dtype=scalar_t),  # type: ignore
    ):
        lane = wp.int32(0)
        lanes = wp.int32(1)
        if wp.static(tiled):
            i, lane = wp.tid()
            lanes = wp.block_dim()
        else:
            i = wp.tid()
        if i >= queryState.positions.shape[0]:
            return
        gi = i + rowStart
        iPtcl = getParticleData(queryState, i)
        dm = scalar_t(0.0)
        dp = zero_like_warp(output_dp[i])
        de = scalar_t(0.0)
        numOffsets = gridState.numOffsets if not useAdjacency else 1
        for o in range(numOffsets):
            beginIndex, numIndices = getIndexRangeLane(i, o, lane, lanes, useAdjacency, adjacencyState, gridState, queryState, domainState)
            if beginIndex < 0:
                continue
            dm, dp, de = mfmFlux_Func_i(
                gi, iPtcl, referenceState, domainState, kernelProperties, beginIndex, numIndices,
                adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
                rho, vel, pres, gRho, gVel, gP, aRho, aVel, aP, vol, Einv, lam, condBad,
                gamma, dt, mode, order, psi1, psi2, power, timeCentred, centred, areaCap, retry, massLimit, faceGuard, closureCap, dm, dp, de)
        if wp.static(tiled):
            dm = laneSum(dm)
            dp = laneSum(dp)
            de = laneSum(de)
        if lane != 0:
            return
        # rates dQ/dt = -sum_j |A| F with the sign convention folded into the accumulation above
        output_dm[i] = dm
        output_dp[i] = dp
        output_de[i] = de
    return mfmFlux_Kernel


mfmFlux_Kernel = _makeFluxKernel(False)
mfmFlux_KernelTiled = _makeFluxKernel(True)

_FLUX_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmFlux_Kernel,
    tiledKernel=mfmFlux_KernelTiled,
    defaultNeighborLanes=1,
    chunkedNeighborLanes=32,
    outputs=(OutputSpec(dtype=scalar_t), OutputSpec(dtype=_vecDtype), OutputSpec(dtype=scalar_t)),
    extras=(ExtraSpec("rho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("vel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("pres", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("gRho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("gVel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("gP", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("aRho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("aVel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("aP", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("vol", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("Einv", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("lam", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("condBad", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("gamma", ExtraKind.SCALAR), ExtraSpec("dt", ExtraKind.SCALAR), ExtraSpec("mode", ExtraKind.SCALAR),
            ExtraSpec("order", ExtraKind.SCALAR), ExtraSpec("psi1", ExtraKind.SCALAR), ExtraSpec("psi2", ExtraKind.SCALAR),
            ExtraSpec("power", ExtraKind.SCALAR), ExtraSpec("timeCentred", ExtraKind.SCALAR),
            ExtraSpec("centred", ExtraKind.SCALAR), ExtraSpec("areaCap", ExtraKind.SCALAR), ExtraSpec("retry", ExtraKind.SCALAR),
            ExtraSpec("massLimit", ExtraKind.SCALAR), ExtraSpec("faceGuard", ExtraKind.SCALAR),
            ExtraSpec("closureCap", ExtraKind.SCALAR), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)



# ---------------------------------------------------------------------------------------
# 5b. per-particle coarse-stencil sums for the cell multigrid of the closure solve
# ---------------------------------------------------------------------------------------

@wp.func
def _wrapDiff(diff: wp.int32, n: wp.int32, periodic: wp.int32):
    if periodic != 0:
        if diff > 1:
            diff = diff - n
        if diff < -1:
            diff = diff + n
    return diff


@wp.kernel(enable_backward=False)
def mfmCoarseStencil_Kernel(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    # canonical ABI prefix -- do not change

    kappa: wp.array(dtype=scalar_t), cellId: wp.array(dtype=wp.int32),
    n0: wp.int32, n1: wp.int32, n2: wp.int32, p0: wp.int32, p1: wp.int32, p2: wp.int32,

    rowStart: wp.int32,
    output_S: wp.array(dtype=Any),  # type: ignore
):
    """``S[i, slot(delta)] = sum_j kappa_ij`` over the neighbours ``j`` whose cell is ``delta`` away from ``i``'s
    (``delta != 0``): the particle's share of the Galerkin coarse operator ``P^T L P`` of the cell aggregation."""
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    gi = i + rowStart
    iPtcl = getParticleData(queryState, i)
    S = zero_like_warp(output_S[i])
    dim = domainState.dim
    ci = cellId[gi]
    cz = ci % n2
    cy = (ci // n2) % n1
    cx = ci // (n2 * n1)
    numOffsets = gridState.numOffsets if not useAdjacency else 1
    for o in range(numOffsets):
        beginIndex, numIndices = getIndexRangeLane(i, o, 0, 1, useAdjacency, adjacencyState, gridState, queryState, domainState)
        if beginIndex < 0:
            continue
        offsetArray = adjacencyState.neighborList if useAdjacency else gridState.sortIndex
        for n in range(numIndices):
            j = wp.int32(offsetArray[beginIndex + offset_t(n)])
            if j == gi:
                continue
            jPtcl = getParticleData(referenceState, j)
            if wp.length(computeDistanceVec(iPtcl.position, jPtcl.position, domainState)) > wp.max(iPtcl.support, jPtcl.support):
                continue
            cj = cellId[j]
            jz = cj % n2
            jy = (cj // n2) % n1
            jx = cj // (n2 * n1)
            dx = _wrapDiff(jx - cx, n0, p0)
            dy = _wrapDiff(jy - cy, n1, p1)
            dz = _wrapDiff(jz - cz, n2, p2)
            if dx == 0 and dy == 0 and dz == 0:
                continue
            if dx < -1 or dx > 1 or dy < -1 or dy > 1 or dz < -1 or dz > 1:
                continue
            slot = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)
            if dim == 2:
                slot = (dx + 1) * 3 + (dy + 1)
            if dim == 1:
                slot = dx + 1
            S[slot] += kappa[beginIndex + offset_t(n)]
    output_S[i] = S


def _stencilDtype(ctx, extras):
    return vector(length=3 ** _dimOf(ctx, extras), dtype=scalar_t)


_COARSE_STENCIL_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmCoarseStencil_Kernel, outputs=(OutputSpec(dtype=_stencilDtype),),
    extras=(ExtraSpec("kappa", ExtraKind.CHUNK_TENSOR, RowRole.CHUNK), ExtraSpec("cellId", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("n0", ExtraKind.SCALAR), ExtraSpec("n1", ExtraKind.SCALAR), ExtraSpec("n2", ExtraKind.SCALAR),
            ExtraSpec("p0", ExtraKind.SCALAR), ExtraSpec("p1", ExtraKind.SCALAR), ExtraSpec("p2", ExtraKind.SCALAR), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)

# ---------------------------------------------------------------------------------------
# 6. signal-velocity time step
# ---------------------------------------------------------------------------------------

def _makeTimestepKernel(tiled: bool):
    @wp.kernel(name="mfmTimestep_KernelTiled" if tiled else "mfmTimestep_Kernel", enable_backward=False)
    def mfmTimestep_Kernel(
        queryState: Any, referenceState: Any, domainState: domainData,
        useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
        correctionData: Any, kernelProperties: kernelState,
        # canonical ABI prefix -- do not change

        rho: wp.array(dtype=scalar_t), vel: wp.array(dtype=Any), pres: wp.array(dtype=scalar_t),  # type: ignore
        gamma: scalar_t, cfl: scalar_t,

        rowStart: wp.int32,
        output_dt: wp.array(dtype=scalar_t),  # type: ignore
    ):
        lane = wp.int32(0)
        lanes = wp.int32(1)
        if wp.static(tiled):
            i, lane = wp.tid()
            lanes = wp.block_dim()
        else:
            i = wp.tid()
        if i >= queryState.positions.shape[0]:
            return
        gi = i + rowStart
        iPtcl = getParticleData(queryState, i)
        ci = wp.sqrt(gamma * pres[gi] / rho[gi])
        vsig = scalar_t(2.0) * ci
        numOffsets = gridState.numOffsets if not useAdjacency else 1
        for o in range(numOffsets):
            beginIndex, numIndices = getIndexRangeLane(i, o, lane, lanes, useAdjacency, adjacencyState, gridState, queryState, domainState)
            if beginIndex < 0:
                continue
            offsetArray = adjacencyState.neighborList if useAdjacency else gridState.sortIndex
            for n in range(numIndices):
                j = wp.int32(offsetArray[beginIndex + offset_t(n)])
                if j == gi:
                    continue
                jPtcl = getParticleData(referenceState, j)
                d = -computeDistanceVec(iPtcl.position, jPtcl.position, domainState)
                r = wp.length(d)
                if r > wp.max(iPtcl.support, jPtcl.support):
                    continue
                cj = wp.sqrt(gamma * pres[j] / rho[j])
                approach = wp.min(scalar_t(0.0), wp.dot(vel[j] - vel[gi], d) / wp.max(r, scalar_t(_TINY)))
                vsig = wp.max(vsig, ci + cj - approach)
        if wp.static(tiled):
            vsig = wp.tile_max(wp.tile(vsig, preserve_type=True))[0]
        if lane != 0:
            return
        output_dt[i] = scalar_t(2.0) * cfl * iPtcl.support / vsig
    return mfmTimestep_Kernel


mfmTimestep_Kernel = _makeTimestepKernel(False)
mfmTimestep_KernelTiled = _makeTimestepKernel(True)

_TIMESTEP_SPEC = OperatorSpec(
    rowChunked=True,
    kernel=mfmTimestep_Kernel,
    tiledKernel=mfmTimestep_KernelTiled,
    defaultNeighborLanes=1,
    chunkedNeighborLanes=32, outputs=(OutputSpec(dtype=scalar_t),),
    extras=(ExtraSpec("rho", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("vel", ExtraKind.TENSOR, RowRole.REFERENCE), ExtraSpec("pres", ExtraKind.TENSOR, RowRole.REFERENCE),
            ExtraSpec("gamma", ExtraKind.SCALAR), ExtraSpec("cfl", ExtraKind.SCALAR), ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)


# ---------------------------------------------------------------------------------------
# python entry points (thin: build the context, launch)
# ---------------------------------------------------------------------------------------

def _ctx(particles, props, domain, adjacency):
    return SPHContext(query=particles, properties=props, domain=domain, adjacency=adjacency,
                      corrections=Corrections(volumes=(None, None)))


def mfmMomentsWarp(particles, props, domain, adjacency=None):
    with record_function("warpSPH[MFMMoments]"):
        return launchOperator(_MOMENTS_SPEC, _ctx(particles, props, domain, adjacency), rowStart=0)


def mfmGradientsWarp(particles, props, domain, adjacency, rho, vel, pres, Einv, deficient):
    with record_function("warpSPH[MFMGradients]"):
        return launchOperator(_GRADIENTS_SPEC, _ctx(particles, props, domain, adjacency), rho=rho, vel=vel, pres=pres,
                              Einv=Einv, deficient=deficient, rowStart=0)


def mfmLimiterWarp(particles, props, domain, adjacency, rho, vel, pres, gRho, gVel, gP, beta):
    with record_function("warpSPH[MFMLimiter]"):
        return launchOperator(_LIMITER_SPEC, _ctx(particles, props, domain, adjacency), rho=rho, vel=vel, pres=pres,
                              gRho=gRho, gVel=gVel, gP=gP, beta=beta, rowStart=0)


def mfmClosureResidualWarp(particles, props, domain, adjacency, vol, Einv, condBad, centred=1, areaCap=0):
    with record_function("warpSPH[MFMClosureResidual]"):
        return launchOperator(_CLOSURE_RES_SPEC, _ctx(particles, props, domain, adjacency), vol=vol, Einv=Einv,
                              condBad=condBad, centred=int(centred), areaCap=int(areaCap), rowStart=0)


def mfmClosureWeightsWarp(particles, props, domain, adjacency, vol, Einv, condBad, power, centred=1, areaCap=0):
    with record_function("warpSPH[MFMClosureWeights]"):
        return launchOperator(_CLOSURE_W_SPEC, _ctx(particles, props, domain, adjacency), vol=vol, Einv=Einv,
                              condBad=condBad, centred=int(centred), areaCap=int(areaCap), power=scalar_t(power), rowStart=0)


def mfmClosureMatvecWarp(particles, props, domain, adjacency, kappa, p):
    with record_function("warpSPH[MFMClosureMatvec]"):
        return launchOperator(_CLOSURE_MV_SPEC, _ctx(particles, props, domain, adjacency), kappa=kappa, p=p, rowStart=0)


def mfmFluxWarp(particles, props, domain, adjacency, rho, vel, pres, gRho, gVel, gP, aRho, aVel, aP, vol, Einv, lam,
                condBad, gamma, dt, mode, order, psi1, psi2, power, timeCentred, centred=1, areaCap=0, retry=1,
                massLimit=0.1, faceGuard=0, closureCap=0.0):
    if isinstance(gamma, (wp.float16, wp.float32, wp.float64)):
        gamma = gamma.value
    gamma = checkedGamma(gamma, get_torch_precision())
    order = checkedOrder(order)
    with record_function("warpSPH[MFMFlux]"):
        return launchOperator(
            _FLUX_SPEC, _ctx(particles, props, domain, adjacency), rho=rho, vel=vel, pres=pres, gRho=gRho, gVel=gVel,
            gP=gP, aRho=aRho, aVel=aVel, aP=aP, vol=vol, Einv=Einv, lam=lam, condBad=condBad, gamma=scalar_t(gamma), dt=scalar_t(dt),
            mode=int(mode), order=order, psi1=scalar_t(psi1), psi2=scalar_t(psi2), power=scalar_t(power),
            timeCentred=int(timeCentred), centred=int(centred), areaCap=int(areaCap), retry=int(retry), massLimit=scalar_t(massLimit),
            faceGuard=int(faceGuard), closureCap=scalar_t(closureCap), rowStart=0)


def mfmTimestepWarp(particles, props, domain, adjacency, rho, vel, pres, gamma, cfl):
    with record_function("warpSPH[MFMTimestep]"):
        return launchOperator(_TIMESTEP_SPEC, _ctx(particles, props, domain, adjacency), rho=rho, vel=vel, pres=pres,
                              gamma=scalar_t(gamma), cfl=scalar_t(cfl), rowStart=0)


def mfmCoarseStencilWarp(particles, props, domain, adjacency, kappa, cellId, n, periodic):
    with record_function("warpSPH[MFMCoarseStencil]"):
        return launchOperator(
            _COARSE_STENCIL_SPEC, _ctx(particles, props, domain, adjacency), kappa=kappa, cellId=cellId,
            n0=int(n[0]), n1=int(n[1]), n2=int(n[2]), p0=int(periodic[0]), p1=int(periodic[1]), p2=int(periodic[2]), rowStart=0)
