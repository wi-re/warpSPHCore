"""Shared checks for the corrected Laplacian geometry JVP entry points."""

import os

os.environ.setdefault("warpSPHCore_PRECISION", "float64")

import torch
import warp as wp

from _gradcheck_common import DEVICE, DTYPE, KERNEL, build_adjacency, line_case, make_domain
from warpSPHCore import OperationProperties, ParticleState, ParticleTangentState, warpOperation
from warpSPHCore.crk import computeCRKFactorsJVP
from warpSPHCore.dataTypes import (
    CRKState,
    CRKTangentState,
    RenormalizationState,
    RenormalizationTangentState,
)
from warpSPHCore.enumTypes import GradientScheme, OperationDirection, SupportScheme, WarpOperation
from warpSPHCore.renorm import computeRenormalizationMatricesJVP


def _compute_densities(positions, supports, masses, kinds, domain, adjacency):
    p = ParticleState(
        positions=positions.detach(), supports=supports.detach(),
        masses=masses.detach(), densities=None, kinds=kinds,
    )
    rho = warpOperation(
        p,
        OperationProperties(
            kernel=KERNEL, operation=WarpOperation.Density,
            supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
        ),
        domain, adjacency=adjacency,
    )
    return rho.detach().clone().requires_grad_(True)


def _report_result(laplacian_jvp, correction: str, ok: bool) -> int:
    print()
    if ok:
        print("ALL PASSED.")
    else:
        print(f"FAILED -- {laplacian_jvp.__name__} {correction} gradcheck.")
    return 0 if ok else 1


# The direct gradchecks isolate correction-state and tangent-state tensor
# wiring. The 1D fixtures include exact self-pairs. The derived-state cases
# recompute the correction and its tangent from the perturbed leaves.
def _check_crk_tensors(laplacian_jvp) -> bool:
    domain = make_domain(dim=1)
    n = 6
    positions, supports, masses = line_case(n)
    adjacency, kinds = build_adjacency(positions, supports, masses, domain)
    densities = _compute_densities(positions, supports, masses, kinds, domain, adjacency)

    pos = positions.detach().clone().requires_grad_(True)
    sup = supports.detach().clone().requires_grad_(True)
    dens = densities.detach().clone().requires_grad_(True)
    tqp = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    tqs = (0.01 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    qval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)
    rval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)

    crk_A = (0.5 + 0.1 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    crk_B = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    crk_gradA = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    crk_gradB = (0.1 * torch.randn(n, 1, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    d_crk_A = (0.1 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    d_crk_B = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    d_crk_gradA = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    d_crk_gradB = (0.1 * torch.randn(n, 1, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)

    def f(pos, sup, dens, tqp, tqs, qval, rval, cA, cB, cgA, cgB, dcA, dcB, dcgA, dcgB):
        p = ParticleState(
            positions=pos, supports=sup, masses=masses.detach(), densities=dens, kinds=kinds,
        )
        crkState = CRKState(A=cA, B=cB, gradA=cgA, gradB=cgB)
        crkTangentState = CRKTangentState(A=dcA, B=dcB, gradA=dcgA, gradB=dcgB)
        return laplacian_jvp(
            p, domain, KERNEL, SupportScheme.Gather, adjacency,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            queryValues=qval, referenceValues=rval,
            crkState=crkState, crkTangentState=crkTangentState,
            gradientMode=GradientScheme.Naive,
        )

    inputs = (
        pos, sup, dens, tqp, tqs, qval, rval,
        crk_A, crk_B, crk_gradA, crk_gradB, d_crk_A, d_crk_B, d_crk_gradA, d_crk_gradB,
    )
    ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)
    print("Direct-tensor CRK gradcheck "
          "(crkState/crkTangentState as independent leaves, self-pairs present):", ok)
    return bool(ok)


def _check_derived_crk(laplacian_jvp) -> bool:
    domain = make_domain(dim=1)
    n = 6
    positions, supports, masses = line_case(n)
    adjacency, kinds = build_adjacency(positions, supports, masses, domain)
    densities = _compute_densities(positions, supports, masses, kinds, domain, adjacency)

    pos = positions.detach().clone().requires_grad_(True)
    sup = supports.detach().clone().requires_grad_(True)
    mass = masses.detach().clone().requires_grad_(True)
    dens = densities.detach().clone().requires_grad_(True)
    tqp = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    tqs = (0.01 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    trm = (0.1 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    qval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)
    rval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)

    def f(pos, sup, mass, dens, tqp, tqs, trm, qval, rval):
        p = ParticleState(positions=pos, supports=sup, masses=mass, densities=dens, kinds=kinds)
        _, _, crkState, crkTangentState = computeCRKFactorsJVP(
            p, domain, KERNEL,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            operationMode=OperationDirection.AllToAll, adjacency=adjacency,
        )
        return laplacian_jvp(
            p, domain, KERNEL, SupportScheme.Gather, adjacency,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(
                positions=tqp, supports=tqs, masses=trm, densities=None,
            ),
            queryValues=qval, referenceValues=rval,
            crkState=crkState, crkTangentState=crkTangentState,
            gradientMode=GradientScheme.Naive,
        )

    inputs = (pos, sup, mass, dens, tqp, tqs, trm, qval, rval)
    ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)
    print("End-to-end CRK gradcheck (crkState/crkTangentState derived from positions):", ok)
    return bool(ok)


def run_crk_gradchecks(laplacian_jvp) -> int:
    wp.init()
    direct_ok = _check_crk_tensors(laplacian_jvp)
    derived_ok = _check_derived_crk(laplacian_jvp)
    return _report_result(laplacian_jvp, "CRK", direct_ok and derived_ok)


def _check_renorm_tensors(laplacian_jvp) -> bool:
    domain = make_domain(dim=1)
    n = 6
    positions, supports, masses = line_case(n)
    adjacency, kinds = build_adjacency(positions, supports, masses, domain)
    densities = _compute_densities(positions, supports, masses, kinds, domain, adjacency)

    pos = positions.detach().clone().requires_grad_(True)
    sup = supports.detach().clone().requires_grad_(True)
    dens = densities.detach().clone().requires_grad_(True)
    tqp = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    tqs = (0.01 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    qval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)
    rval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)

    # dim=1 renormalization matrices are (n,1,1) -- an invertible 1x1 "matrix" is
    # just a nonzero scalar, matching gradcheck_tier2_jvp_gradient_renorm.py's own
    # dim=1 convention.
    renorm_L = (1.0 + 0.1 * torch.randn(n, 1, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    d_renorm_L = (0.1 * torch.randn(n, 1, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)

    def f(pos, sup, dens, tqp, tqs, qval, rval, L, dL):
        p = ParticleState(
            positions=pos, supports=sup, masses=masses.detach(), densities=dens, kinds=kinds,
        )
        renormState = RenormalizationState(renormalizationMatrices=L)
        renormTangentState = RenormalizationTangentState(renormalizationMatrices=dL)
        return laplacian_jvp(
            p, domain, KERNEL, SupportScheme.Gather, adjacency,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            queryValues=qval, referenceValues=rval,
            renormalizationState=renormState, renormalizationTangentState=renormTangentState,
            gradientMode=GradientScheme.Naive,
        )

    inputs = (pos, sup, dens, tqp, tqs, qval, rval, renorm_L, d_renorm_L)
    ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)
    print("Direct-tensor renorm gradcheck "
          "(renormalizationState/renormalizationTangentState as independent leaves, self-pairs present):", ok)
    return bool(ok)


def _check_derived_renorm(laplacian_jvp) -> bool:
    domain = make_domain(dim=1)
    n = 6
    positions, supports, masses = line_case(n)
    adjacency, kinds = build_adjacency(positions, supports, masses, domain)
    densities = _compute_densities(positions, supports, masses, kinds, domain, adjacency)

    pos = positions.detach().clone().requires_grad_(True)
    sup = supports.detach().clone().requires_grad_(True)
    mass = masses.detach().clone().requires_grad_(True)
    dens = densities.detach().clone().requires_grad_(True)
    tqp = (0.1 * torch.randn(n, 1, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    tqs = (0.01 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    trm = (0.1 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    trd = (0.1 * torch.randn(n, dtype=DTYPE, device=DEVICE)).requires_grad_(True)
    qval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)
    rval = torch.randn(n, dtype=DTYPE, device=DEVICE, requires_grad=True)

    def f(pos, sup, mass, dens, tqp, tqs, trm, trd, qval, rval):
        p = ParticleState(positions=pos, supports=sup, masses=mass, densities=dens, kinds=kinds)
        renormProperties = OperationProperties(
            kernel=KERNEL, operation=WarpOperation.Laplacian,
            supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
        )
        _, _, renormState, renormTangentState = computeRenormalizationMatricesJVP(
            p, renormProperties, domain,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(
                positions=tqp, supports=tqs, masses=trm, densities=trd,
            ),
            adjacency=adjacency,
        )
        return laplacian_jvp(
            p, domain, KERNEL, SupportScheme.Gather, adjacency,
            queryTangentState=ParticleTangentState(positions=tqp, supports=tqs, masses=None),
            referenceTangentState=ParticleTangentState(
                positions=tqp, supports=tqs, masses=trm, densities=trd,
            ),
            queryValues=qval, referenceValues=rval,
            renormalizationState=renormState, renormalizationTangentState=renormTangentState,
            gradientMode=GradientScheme.Naive,
        )

    inputs = (pos, sup, mass, dens, tqp, tqs, trm, trd, qval, rval)
    ok = torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)
    print("End-to-end renorm gradcheck "
          "(renormalizationState/renormalizationTangentState derived from positions):", ok)
    return bool(ok)


def run_renorm_gradchecks(laplacian_jvp) -> int:
    wp.init()
    direct_ok = _check_renorm_tensors(laplacian_jvp)
    derived_ok = _check_derived_renorm(laplacian_jvp)
    return _report_result(laplacian_jvp, "renormalization", direct_ok and derived_ok)
