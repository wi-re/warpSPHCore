"""In-process standing test for `warpOperationJVP`'s geometry JVP Laplacian
(Default scheme) branch (`warpier_tier2_jvp_remaining_work_plan.md`'s
Dot/Default follow-up, resolved 2026-08-20): asserts
`computeSPHLaplacianDefaultGeometryJVP` matches a reverse-mode-Jacobian
reference on the production `warpOperation(Laplacian, laplacianMode=Default)`
call, same pattern as `test_forward_mode_geometry_jvp_laplacian_brookshaw.py`.

Default (`computeDotLaplacian`, `math/wp_laplaciandot.py`) has no dim-block
restriction (unlike Dot) -- it's Brookshaw's own `-2*q_ij*P` formula one
quotient-rule level deeper, broadcast elementwise, so scalar fields are
in-scope in every dimension.
"""

from __future__ import annotations

import pytest
import torch

from _geometry_jvp_cases import DEVICE, DTYPE, KERNEL, _densities_for, _grid_case_2d, _line_case, _make_domain
from _laplacian_jvp_cases import laplacian_case, laplacian_jvp_products, minimal_laplacian_case

from warpSPHCore import (
    ParticleState,
    ParticleTangentState,
    radiusSearchCompactHashMap,
    warpOperationJVP,
)
from warpSPHCore.enumTypes import GradientScheme, LaplacianScheme, SupportScheme


@pytest.mark.parametrize("scheme", list(GradientScheme))
def test_laplacianDefaultGeometryJVP_combined_matches_jacobian_reference_2d(scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Default, SupportScheme.Gather, scheme,
        seed_key=("combined", SupportScheme.Gather, scheme), combined=True,
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric, SupportScheme.KernelMeanSymmetric, SupportScheme.SuperSymmetric])
def test_laplacianDefaultGeometryJVP_matches_jacobian_reference_1d(mode, scheme):
    case = laplacian_case(_line_case(), SupportScheme.KernelMeanSymmetric)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Default, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianDefaultGeometryJVP_matches_jacobian_reference_2d(mode, scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Default, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


def _minimal_case():
    return minimal_laplacian_case(_line_case(), LaplacianScheme.Default)


def test_laplacianDefaultGeometryJVP_rejects_missing_values():
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    with pytest.raises(ValueError, match="queryValues"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None))


def test_laplacianDefaultGeometryJVP_accepts_crkState_and_renormalizationState():
    # warpier_tier2_correction_jvp_plan.md follow-up (2026-08-21, after the
    # plan's own phases (a1)-(f) closed): CRK/renormalization tangent support
    # extended from Brookshaw-only to Dot/Default -- both no longer raise
    # here (with or without their own tangent counterpart), and may be
    # supplied simultaneously (a separate follow-up landed in the same pass).
    # Naive stays permanently rejected -- see
    # test_laplacianGeometryJVP_naive_still_rejects_crkState in
    # test_forward_mode_geometry_jvp_laplacian_brookshaw.py.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    from warpSPHCore.dataTypes import CRKState, RenormalizationState
    n = positions.shape[0]
    crkDummy = CRKState(A=torch.zeros(n, dtype=DTYPE), B=torch.zeros(n, 1, dtype=DTYPE),
                        gradA=torch.zeros(n, 1, dtype=DTYPE), gradB=torch.zeros(n, 1, 1, dtype=DTYPE))
    renormDummy = RenormalizationState(renormalizationMatrices=torch.zeros(n, 1, 1, dtype=DTYPE))

    result = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                              crkState=crkDummy,
                              queryValues=qv, referenceValues=rv)
    assert torch.isfinite(result).all()

    result = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                              renormalizationState=renormDummy,
                              queryValues=qv, referenceValues=rv)
    assert torch.isfinite(result).all()

    result = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                              crkState=crkDummy, renormalizationState=renormDummy,
                              queryValues=qv, referenceValues=rv)
    assert torch.isfinite(result).all()


def test_laplacianDefaultGeometryJVP_geometryOnly_unchanged_when_combination_allowed():
    # Regression guard (warpier_tier2_combined_jvp_plan.md step 5): the
    # geometry-only path (no value tangent supplied) must return exactly
    # what it did before the combined path was added.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    dpos = torch.zeros_like(positions)
    viaJVP = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv)
    from warpSPHCore.coreOperations import computeSPHLaplacianDefaultGeometryJVP
    direct = computeSPHLaplacianDefaultGeometryJVP(
        p0, domain, props.kernel, props.supportMode, adjacency,
        queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv,
        gradientMode=props.gradientMode,
    )
    torch.testing.assert_close(viaJVP, direct, rtol=0, atol=0)


def test_laplacianDefaultGeometryJVP_grid_traversal_matches_adjacency_traversal():
    # computeSPHLaplacianDefaultGeometryJVP (CSR, warpier_tier2_jvp_csr_backend_plan.md)
    # also supports grid (CompactHashMap) traversal -- exercised here via a
    # direct import against the low-level function, independent of
    # warpOperationJVP.
    from warpSPHCore.coreOperations import computeSPHLaplacianDefaultGeometryJVP

    positions, supports, masses = _grid_case_2d()
    domain = _make_domain(dim=2)
    n = positions.shape[0]
    kinds = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    p0_forAdjacency = ParticleState(positions=positions, supports=supports, masses=masses, densities=None, kinds=kinds)
    adjacency = radiusSearchCompactHashMap(p0_forAdjacency, domain, mode=SupportScheme.Gather)
    hashMap = adjacency.hashMap
    assert hashMap is not None

    densities = _densities_for(positions, supports, masses, kinds, domain, adjacency)
    p0 = ParticleState(positions=positions, supports=supports, masses=masses, densities=densities, kinds=kinds)

    torch.manual_seed(2)
    queryValues = torch.randn(n, dtype=DTYPE, device=DEVICE)
    referenceValues = torch.randn(n, dtype=DTYPE, device=DEVICE)
    dpos = torch.randn_like(positions)
    dsup = torch.randn_like(supports) * 0.1
    dmass = torch.randn_like(masses)
    ddensity = torch.randn_like(densities) * 0.1

    common = dict(
        queryParticles=p0, domain=domain, kernel=KERNEL, supportMode=SupportScheme.Gather,
        queryTangentState=ParticleTangentState(positions=dpos, supports=dsup, masses=None, densities=ddensity),
        referenceTangentState=ParticleTangentState(positions=dpos, supports=dsup, masses=dmass, densities=ddensity),
        queryValues=queryValues, referenceValues=referenceValues,
        gradientMode=GradientScheme.Symmetric,
    )
    viaAdjacency = computeSPHLaplacianDefaultGeometryJVP(adjacency=adjacency, **common)
    viaGrid = computeSPHLaplacianDefaultGeometryJVP(adjacency=hashMap, **common)

    torch.testing.assert_close(viaGrid, viaAdjacency, rtol=1e-5, atol=1e-6)
