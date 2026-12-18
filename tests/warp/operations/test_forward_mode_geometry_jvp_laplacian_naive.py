"""In-process standing test for `warpOperationJVP`'s geometry JVP Laplacian
(Naive scheme) branch (`warpier_tier2_operators_plan.md` Step 8,
`warpier_adjoint.md` Tier 2.3): asserts `computeSPHLaplacianNaiveGeometryJVP`
matches a reverse-mode-Jacobian reference on the production
`warpOperation(Laplacian, laplacianMode=Naive)` call, same pattern as
`test_forward_mode_geometry_jvp_laplacian_brookshaw.py`.

Also checks the genuine structural finding `warpier_adjoint.md` Tier 2.3
surfaced: unlike Tier 2.1/2.2's kernel value/gradient, `sphKernelLaplacian`
never gained an explicit `KernelMeanSymmetric` branch, so KernelMeanSymmetric
and SuperSymmetric give genuinely *different* results here (not identical,
as they are for every other operator in this plan).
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


# The apparent-volume ternary-to-if/else refactor moved one Gather/Symmetric
# result by about 1 part in 300 in the FP32 2D geometry-only check, even
# with useVolume=False. See the 2026-08-21 correction in docs/lessons_learned.md.
GEOMETRY_RTOL = 5e-3


@pytest.mark.parametrize("scheme", list(GradientScheme))
def test_laplacianNaiveGeometryJVP_combined_matches_jacobian_reference_2d(scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, SupportScheme.Gather, scheme,
        seed_key=("combined", SupportScheme.Gather, scheme), combined=True,
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric, SupportScheme.SuperSymmetric])
def test_laplacianNaiveGeometryJVP_matches_jacobian_reference_1d(mode, scheme):
    case = laplacian_case(_line_case(), SupportScheme.KernelMeanSymmetric)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=GEOMETRY_RTOL, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianNaiveGeometryJVP_matches_jacobian_reference_2d(mode, scheme):
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, mode, scheme,
        seed_key=(mode, scheme),
    )
    torch.testing.assert_close(assembled, reference, rtol=GEOMETRY_RTOL, atol=1e-5)


def test_laplacianNaiveGeometryJVP_kernelMeanSymmetric_differs_from_superSymmetric():
    # warpier_adjoint.md Tier 2.3's structural finding: sphKernelLaplacian never got
    # an explicit KernelMeanSymmetric branch, so (unlike every other operator in this
    # plan) the two schemes are NOT identical here -- the mirror image of Tier 2.2's
    # "assert identical" check.
    case = laplacian_case(_line_case(), SupportScheme.KernelMeanSymmetric)
    kms, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, SupportScheme.KernelMeanSymmetric, GradientScheme.Naive,
        seed_key=(SupportScheme.KernelMeanSymmetric, GradientScheme.Naive),
    )
    torch.testing.assert_close(kms, reference, rtol=GEOMETRY_RTOL, atol=1e-5)
    ss, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, SupportScheme.SuperSymmetric, GradientScheme.Naive,
        seed_key=(SupportScheme.SuperSymmetric, GradientScheme.Naive),
    )
    torch.testing.assert_close(ss, reference, rtol=GEOMETRY_RTOL, atol=1e-5)
    assert not torch.allclose(kms, ss, atol=1e-6), "KernelMeanSymmetric and SuperSymmetric should genuinely differ for the Naive Laplacian JVP"


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianNaiveGeometryJVP_matches_jacobian_reference_vectorField_2d(mode, scheme):
    # Naive accepted only scalar fields before the 2026-08-25 fix.
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Naive, mode, scheme,
        seed_key=("vector", mode, scheme), field_shape=(2,),
    )
    torch.testing.assert_close(assembled, reference, rtol=GEOMETRY_RTOL, atol=1e-5)


def _minimal_case():
    return minimal_laplacian_case(_line_case(), LaplacianScheme.Naive)


def test_laplacianNaiveGeometryJVP_rejects_missing_values():
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    with pytest.raises(ValueError, match="queryValues"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None))


def test_laplacianNaiveGeometryJVP_geometryOnly_unchanged_when_combination_allowed():
    # Regression guard (warpier_tier2_combined_jvp_plan.md step 5): the
    # geometry-only path (no value tangent supplied) must return exactly
    # what it did before the combined path was added.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case()
    dpos = torch.zeros_like(positions)
    viaJVP = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv)
    from warpSPHCore.coreOperations import computeSPHLaplacianNaiveGeometryJVP
    direct = computeSPHLaplacianNaiveGeometryJVP(
        p0, domain, props.kernel, props.supportMode, adjacency,
        queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv,
        gradientMode=props.gradientMode,
    )
    torch.testing.assert_close(viaJVP, direct, rtol=0, atol=0)


def test_laplacianNaiveGeometryJVP_grid_traversal_matches_adjacency_traversal():
    # computeSPHLaplacianNaiveGeometryJVP (CSR, warpier_tier2_jvp_csr_backend_plan.md)
    # also supports grid (CompactHashMap) traversal -- exercised here via a
    # direct import against the low-level function, independent of
    # warpOperationJVP.
    from warpSPHCore.coreOperations import computeSPHLaplacianNaiveGeometryJVP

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
    viaAdjacency = computeSPHLaplacianNaiveGeometryJVP(adjacency=adjacency, **common)
    viaGrid = computeSPHLaplacianNaiveGeometryJVP(adjacency=hashMap, **common)

    torch.testing.assert_close(viaGrid, viaAdjacency, rtol=1e-5, atol=1e-6)
