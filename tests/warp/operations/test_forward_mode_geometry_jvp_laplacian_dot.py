"""In-process standing test for `warpOperationJVP`'s geometry JVP Laplacian
(Dot scheme) branch (`warpier_tier2_jvp_remaining_work_plan.md`'s Dot/Default
follow-up, resolved 2026-08-20): asserts `computeSPHLaplacianDotGeometryJVP`
matches a reverse-mode-Jacobian reference on the production
`warpOperation(Laplacian, laplacianMode=Dot)` call, same pattern as
`test_forward_mode_geometry_jvp_laplacian_brookshaw.py`.

Dot (`computeLaplacianDot2`, `math/wp_laplaciandot.py`, DJ Price SPH/MHD eq
96) projects `dim`-sized blocks of the field against `n_ij`, so unlike
Brookshaw/Naive/Default it needs a genuinely vector-valued field
(`queryValues`/`referenceValues` shape `(n, dim)`) in >1D -- `wp_laplacian.py`
itself rejects a scalar field for this scheme there. 1D is the degenerate
case where a scalar field is still in-scope (block size 1).

**History:** this test originally used finite differences instead of the
usual jacobian reference, because `computeLaplacianDot2`'s own automatic
(`wp.Tape`) reverse-mode adjoint was wrong (a loop-accumulated `proj` value
consumed by a further non-linear op in the same function -- see
`docs/lessons_learned.md`'s "Warp kernel authoring gotchas"). Both
`computeLaplacianDot2` and Tier-2's own `computeSPHLaplacianDotJVP_Func_i`
have since been fixed by moving that reduction into its own `@wp.func`
(`math/wp_laplaciandot.py`'s `computeDotLaplacian(q_ij, n_ij, dim, base)`
overload / `coreOperations/wp_laplacianJVP.py`'s `_laplacianDotProjJVP`) that
*returns* the accumulated value instead of leaving it as a local used in a
non-linear op later in the same function body -- confirmed fixed via
`torch.autograd.gradcheck` (`scripts/gradcheck/gradcheck_tier2_jvp_laplacian.py`) and
via finite differences agreeing with the (now-correct) jacobian reference
used below.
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
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric, SupportScheme.KernelMeanSymmetric, SupportScheme.SuperSymmetric])
def test_laplacianDotGeometryJVP_matches_jacobian_reference_1d_scalar(mode, scheme):
    # dim=1: block size 1, so a plain scalar field is still in-scope.
    case = laplacian_case(_line_case(), SupportScheme.KernelMeanSymmetric)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Dot, mode, scheme,
        seed_key=(mode, scheme, ()),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
def test_laplacianDotGeometryJVP_combined_matches_jacobian_reference_2d(scheme):
    # dim=2 vector field ((n, 2)): Dot's real intended use, same as the
    # geometry-only 2d vectorField case above.
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Dot, SupportScheme.Gather, scheme,
        seed_key=("combined", SupportScheme.Gather, scheme, (2,)), field_shape=(2,), combined=True,
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("scheme", list(GradientScheme))
@pytest.mark.parametrize("mode", [SupportScheme.Gather, SupportScheme.MeanSymmetric])
def test_laplacianDotGeometryJVP_matches_jacobian_reference_2d_vectorField(mode, scheme):
    # dim=2: Dot needs a genuinely dim-sized-block field -- a (n, 2) vector
    # field (e.g. velocity), the scheme's real intended use.
    case = laplacian_case(_grid_case_2d(), SupportScheme.Gather)
    assembled, reference = laplacian_jvp_products(
        case, LaplacianScheme.Dot, mode, scheme,
        seed_key=(mode, scheme, (2,)), field_shape=(2,),
    )
    torch.testing.assert_close(assembled, reference, rtol=1e-3, atol=1e-5)


def _minimal_case_2d_vector():
    return minimal_laplacian_case(_grid_case_2d(), LaplacianScheme.Dot, field_shape=(2,))


def test_laplacianDotGeometryJVP_rejects_missing_values():
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case_2d_vector()
    with pytest.raises(ValueError, match="queryValues"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None))


def test_laplacianDotGeometryJVP_rejects_scalarField_in_2d():
    # wp_laplacian.py's own restriction, re-enforced by
    # computeSPHLaplacianDotGeometryJVP: a scalar field has no dim-sized
    # blocks to project in >1D.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case_2d_vector()
    n = positions.shape[0]
    scalarValues = torch.randn(n, dtype=DTYPE, device=DEVICE)
    with pytest.raises(ValueError, match="flattened size"):
        warpOperationJVP(p0, props, domain, adjacency=adjacency,
                         queryTangentState=ParticleTangentState(positions=torch.zeros_like(positions), supports=None, masses=None),
                         queryValues=scalarValues, referenceValues=scalarValues)


def test_laplacianDotGeometryJVP_accepts_crkState_and_renormalizationState():
    # warpier_tier2_correction_jvp_plan.md follow-up (2026-08-21, after the
    # plan's own phases (a1)-(f) closed): CRK/renormalization tangent support
    # extended from Brookshaw-only to Dot/Default -- both no longer raise
    # here (with or without their own tangent counterpart), and may be
    # supplied simultaneously (a separate follow-up landed in the same pass).
    # Naive stays permanently rejected -- see
    # test_laplacianGeometryJVP_naive_still_rejects_crkState in
    # test_forward_mode_geometry_jvp_laplacian_brookshaw.py.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case_2d_vector()
    from warpSPHCore.dataTypes import CRKState, RenormalizationState
    n = positions.shape[0]
    crkDummy = CRKState(A=torch.zeros(n, dtype=DTYPE), B=torch.zeros(n, 2, dtype=DTYPE),
                        gradA=torch.zeros(n, 2, dtype=DTYPE), gradB=torch.zeros(n, 2, 2, dtype=DTYPE))
    renormDummy = RenormalizationState(renormalizationMatrices=torch.zeros(n, 2, 2, dtype=DTYPE))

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


def test_laplacianDotGeometryJVP_geometryOnly_unchanged_when_combination_allowed():
    # Regression guard (warpier_tier2_combined_jvp_plan.md step 5): the
    # geometry-only path (no value tangent supplied) must return exactly
    # what it did before the combined path was added.
    positions, p0, domain, adjacency, props, qv, rv = _minimal_case_2d_vector()
    dpos = torch.zeros_like(positions)
    viaJVP = warpOperationJVP(p0, props, domain, adjacency=adjacency,
                              queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv)
    from warpSPHCore.coreOperations import computeSPHLaplacianDotGeometryJVP
    direct = computeSPHLaplacianDotGeometryJVP(
        p0, domain, props.kernel, props.supportMode, adjacency,
        queryTangentState=ParticleTangentState(positions=dpos, supports=None, masses=None), queryValues=qv, referenceValues=rv,
        gradientMode=props.gradientMode,
    )
    torch.testing.assert_close(viaJVP, direct, rtol=0, atol=0)


def test_laplacianDotGeometryJVP_grid_traversal_matches_adjacency_traversal():
    # computeSPHLaplacianDotGeometryJVP (CSR, warpier_tier2_jvp_csr_backend_plan.md)
    # also supports grid (CompactHashMap) traversal -- exercised here via a
    # direct import against the low-level function, independent of
    # warpOperationJVP.
    from warpSPHCore.coreOperations import computeSPHLaplacianDotGeometryJVP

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
    queryValues = torch.randn((n, 2), dtype=DTYPE, device=DEVICE)
    referenceValues = torch.randn((n, 2), dtype=DTYPE, device=DEVICE)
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
    viaAdjacency = computeSPHLaplacianDotGeometryJVP(adjacency=adjacency, **common)
    viaGrid = computeSPHLaplacianDotGeometryJVP(adjacency=hashMap, **common)

    torch.testing.assert_close(viaGrid, viaAdjacency, rtol=1e-5, atol=1e-6)
