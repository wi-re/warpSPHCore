"""In-process standing test for `warpOperationJVP`'s geometry JVP Laplacian
(Brookshaw scheme) branch (`warpier_tier2_operators_plan.md` Step 7,
`warpier_adjoint.md` Tier 2.2): asserts `computeSPHLaplacianBrookshawGeometryJVP`
matches a reverse-mode-Jacobian reference on the production
`warpOperation(Laplacian, laplacianMode=Brookshaw)` call, same pattern as
`test_forward_mode_geometry_jvp_gradient.py`.
"""

from __future__ import annotations

import pytest
import torch

from _geometry_jvp_cases import DEVICE, DTYPE, KERNEL, _densities_for, _grid_case_2d, _line_case, _make_domain
from _laplacian_jvp_cases import laplacian_case, laplacian_jvp_products, minimal_laplacian_case

from warpSPHCore import (
    OperationProperties,
    ParticleState,
    ParticleTangentState,
    radiusSearchCompactHashMap,
    warpOperationJVP,
)
from warpSPHCore.enumTypes import GradientScheme, LaplacianScheme, OperationDirection, SupportScheme, WarpOperation


@pytest.mark.parametrize("scheme", list(GradientScheme))
def test_laplacianBrookshawGeometryJVP_combined_matches_jacobian_reference_2d(scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Brookshaw, SupportScheme.Gather, scheme,
        seed_key=("combined", SupportScheme.Gather, scheme), combined=True,
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianBrookshawGeometryJVP_matches_jacobian_reference_1d(mode, scheme):
    case = laplacian_case(_line_case(), SupportScheme.KernelMeanSymmetric)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Brookshaw, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric, SupportScheme.KernelMeanSymmetric])
def test_laplacianBrookshawGeometryJVP_matches_jacobian_reference_2d(mode, scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Brookshaw, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianBrookshawGeometryJVP_matches_jacobian_reference_vectorField_2d(mode, scheme):
    # A velocity-diffusion consumer hit a kernel dtype mismatch when
    # the geometry JVP accepted only scalar fields. Use (n, dim) values.
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Brookshaw, mode, scheme,
        seed_key=("vector", mode, scheme), field_shape=(2,),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


def _minimal_case():
    return minimal_laplacian_case(_line_case(), LaplacianScheme.Brookshaw)


def test_laplacianBrookshawGeometryJVP_rejects_missing_values():
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    with pytest.raises(ValueError, match="queryValues"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None))


def test_laplacianBrookshawGeometryJVP_accepts_crkState():
    # warpier_tier2_correction_jvp_plan.md phase (e): CRK tangent extension
    # landed for Laplacian's Brookshaw scheme (and Divergence/Curl) --
    # crkState (with or without crkTangentState) no longer raises here. See
    # test_gradientGeometryJVP_accepts_crkState in
    # test_forward_mode_geometry_jvp_gradient.py for phase (c)'s Gradient-only
    # precedent this extends. Naive/Dot/Default stay out of scope (no
    # derivation exists) -- see
    # test_laplacianGeometryJVP_naive_still_rejects_crkState below.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    from warpSPHCore.dataTypes import CRKState, CRKTangentState
    n = positions.shape[0]
    dummy = CRKState(A=torch.zeros(n, dtype=DTYPE), B=torch.zeros(n, 1, dtype=DTYPE),
                     gradA=torch.zeros(n, 1, dtype=DTYPE), gradB=torch.zeros(n, 1, 1, dtype=DTYPE))
    result = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                              crkState=dummy,
                              queryValues=qv, referenceValues=rv)
    assert torch.isfinite(result).all()

    dummyTangent = CRKTangentState(A=torch.zeros(n, dtype=DTYPE), B=torch.zeros(n, 1, dtype=DTYPE),
                                    gradA=torch.zeros(n, 1, dtype=DTYPE), gradB=torch.zeros(n, 1, 1, dtype=DTYPE))
    with pytest.raises(ValueError, match="crkTangentState requires crkState"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         crkTangentState=dummyTangent,
                         queryValues=qv, referenceValues=rv)


def test_laplacianGeometryJVP_naive_still_rejects_crkState():
    # Naive/Dot/Default stay out of CRK scope (warpier_tier2_correction_jvp_plan.md
    # phase (e) only covers Brookshaw) -- verified here for Naive as the
    # representative case; operations.py's own scope check is laplacianMode-
    # generic, not Naive-specific.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    from warpSPHCore.dataTypes import CRKState
    n = positions.shape[0]
    dummy = CRKState(A=torch.zeros(n, dtype=DTYPE), B=torch.zeros(n, 1, dtype=DTYPE),
                     gradA=torch.zeros(n, 1, dtype=DTYPE), gradB=torch.zeros(n, 1, 1, dtype=DTYPE))
    naiveProps = OperationProperties(kernel=KERNEL, operation=WarpOperation.Laplacian,
                                     supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
                                     gradientMode=GradientScheme.Symmetric, laplacianMode=LaplacianScheme.Naive)
    with pytest.raises(NotImplementedError, match="Brookshaw"):
        warpOperationJVP(p0, naiveProps, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         crkState=dummy,
                         queryValues=qv, referenceValues=rv)


def test_laplacianBrookshawGeometryJVP_accepts_renormalizationState():
    # warpier_tier2_correction_jvp_plan.md phase (f): renormalization tangent
    # extension landed for Laplacian's Brookshaw scheme (and Divergence/Curl)
    # -- renormalizationState (with or without renormalizationTangentState)
    # no longer raises here. See test_gradientGeometryJVP_accepts_crkState in
    # test_forward_mode_geometry_jvp_gradient.py for phase (d)'s Gradient-only
    # precedent this extends. Naive/Dot/Default stay out of scope (no
    # derivation exists) -- see
    # test_laplacianGeometryJVP_naive_still_rejects_renormalizationState below.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    from warpSPHCore.dataTypes import RenormalizationState, RenormalizationTangentState
    n = positions.shape[0]
    dummy = RenormalizationState(renormalizationMatrices=torch.zeros(n, 1, 1, dtype=DTYPE))
    result = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                              renormalizationState=dummy,
                              queryValues=qv, referenceValues=rv)
    assert torch.isfinite(result).all()

    dummyTangent = RenormalizationTangentState(renormalizationMatrices=torch.zeros(n, 1, 1, dtype=DTYPE))
    with pytest.raises(ValueError, match="renormalizationTangentState requires renormalizationState"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         renormalizationTangentState=dummyTangent,
                         queryValues=qv, referenceValues=rv)


def test_laplacianGeometryJVP_naive_still_rejects_renormalizationState():
    # Naive/Dot/Default stay out of renormalization scope
    # (warpier_tier2_correction_jvp_plan.md phase (f) only covers Brookshaw) --
    # verified here for Naive as the representative case, same boundary
    # test_laplacianGeometryJVP_naive_still_rejects_crkState checks for CRK.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    from warpSPHCore.dataTypes import RenormalizationState
    n = positions.shape[0]
    dummy = RenormalizationState(renormalizationMatrices=torch.zeros(n, 1, 1, dtype=DTYPE))
    naiveProps = OperationProperties(kernel=KERNEL, operation=WarpOperation.Laplacian,
                                     supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
                                     gradientMode=GradientScheme.Symmetric, laplacianMode=LaplacianScheme.Naive)
    with pytest.raises(NotImplementedError, match="Brookshaw"):
        warpOperationJVP(p0, naiveProps, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         renormalizationState=dummy,
                         queryValues=qv, referenceValues=rv)


def test_laplacianBrookshawGeometryJVP_geometryOnly_unchanged_when_combination_allowed():
    # Regression guard (warpier_tier2_combined_jvp_plan.md step 5): the
    # geometry-only path (no value tangent supplied) must return exactly
    # what it did before the combined path was added.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    dpos = torch.zeros_like(positions)
    viaJVP = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv)
    from warpSPHCore.coreOperations import computeSPHLaplacianBrookshawGeometryJVP
    direct = computeSPHLaplacianBrookshawGeometryJVP(
        p0, domain, props.kernel, props.supportMode, adjacency,
        queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv,
        gradientMode=props.gradientMode,
    )
    torch.testing.assert_close(viaJVP, direct, rtol=0, atol=0)


def test_laplacianBrookshawGeometryJVP_rejects_positiveDivergence():
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    posDivProps = OperationProperties(kernel=KERNEL, operation=WarpOperation.Laplacian,
                                      supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
                                      gradientMode=GradientScheme.Symmetric, laplacianMode=LaplacianScheme.Brookshaw,
                                      positiveDivergence=True)
    with pytest.raises(NotImplementedError, match="geometry JVP"):
        warpOperationJVP(p0, posDivProps, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         queryValues=qv, referenceValues=rv)


def test_laplacianBrookshawGeometryJVP_grid_traversal_matches_adjacency_traversal():
    # computeSPHLaplacianBrookshawGeometryJVP (CSR, warpier_tier2_jvp_csr_backend_plan.md)
    # also supports grid (CompactHashMap) traversal -- exercised here via a
    # direct import against the low-level function, independent of
    # warpOperationJVP.
    from warpSPHCore.coreOperations import computeSPHLaplacianBrookshawGeometryJVP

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
    viaAdjacency = computeSPHLaplacianBrookshawGeometryJVP(adjacency=adjacency, **common)
    viaGrid = computeSPHLaplacianBrookshawGeometryJVP(adjacency=hashMap, **common)

    torch.testing.assert_close(viaGrid, viaAdjacency, rtol=1e-5, atol=1e-6)
