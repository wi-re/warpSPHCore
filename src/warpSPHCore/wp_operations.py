import warp as wp
from warp.types import vector, matrix
from typing import Any, Union
import torch
from ._backend import OPERATORS


from .util import *

from .dataTypes import *
from .math import *
from .kernels import *


from .coreOperations import *
from .enumTypes import *
from .radiusSearch import buildCompactHashMap
from typing import Optional, Tuple
from torch.profiler import profile, ProfilerActivity
from .profiling import record_function            # the gated one (torch's would run its C++ RecordFunction on every call)


# The state-based API dispatches to each operator's state backend directly.
# The flat-tensor API builds the same states before dispatching through it.


def warpOperation(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    queryValues : Optional[torch.Tensor] = None, referenceValues : Optional[torch.Tensor] = None,
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyListWarp, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    preScatteredQuantities: Optional[torch.Tensor] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    consistentDivergence: bool = False,
    covarianceReturnNumNeighbors: bool = False,
):
    if OPERATORS == "native":
        from .coreOperations.native.wrapper import sphOperation
        result = sphOperation(
            queryParticles, operationProperties, domain, queryValues, referenceValues,
            queryVolumes, referenceVolumes, adjacency, referenceParticles,
            preScatteredQuantities, crkState, gradHState, renormalizationState,
            consistentDivergence, covarianceReturnNumNeighbors, backend="native")
        return result

    if operationProperties.operation == WarpOperation.Custom:
        raise ValueError("Custom operations are not supported in warpOperation. Please write your own caller.")
    referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
    referenceValues = referenceValues if referenceValues is not None else queryValues
    referenceVolumes = referenceVolumes if referenceVolumes is not None else queryVolumes

    if gradHState is not None and not isinstance(gradHState, GradHState):
        if isinstance(gradHState, tuple) and len(gradHState) == 2:
            queryOmegas, referenceOmegas = gradHState
        elif isinstance(gradHState, torch.Tensor):
            queryOmegas, referenceOmegas = gradHState, gradHState
        else:
            raise ValueError("Invalid type for gradHState: {}. Must be either GradHState, a tuple of two tensors, or a single tensor.".format(type(gradHState)))
        gradHState = GradHState(queryOmegas=queryOmegas, referenceOmegas=referenceOmegas if referenceOmegas is not None else queryOmegas)

    if renormalizationState is not None and not isinstance(renormalizationState, RenormalizationState):
        if isinstance(renormalizationState, torch.Tensor):
            renormalizationState = RenormalizationState(renormalizationMatrices=renormalizationState)
        else:
            raise ValueError("Invalid type for renormalizationState: {}. Must be either RenormalizationState or torch.Tensor.".format(type(renormalizationState)))

    operation = operationProperties.operation

    with record_function(f"warpSPH - Operation"):
        # Density is special-cased first (same ordering as before the call-graph
        # cleanup): it has no queryValues/referenceValues and no correction paths, so it
        # shouldn't flow through the queryValues/preScatteredQuantities validation below.
        if operation == WarpOperation.Density:
            return _computeSPHDensity_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency,
            )
        elif operation == WarpOperation.Covariance:
            return _computeSPHCovariance_stateBackend(
                queryParticles, operationProperties, domain,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                adjacency=adjacency,
                referenceParticles=referenceParticles,
                crkState=crkState,
                gradHState=gradHState,
                renormalizationState=renormalizationState,
                returnNumNeighbors=covarianceReturnNumNeighbors,
            )

        if queryValues is None and referenceValues is None:
            if preScatteredQuantities is None:
                raise ValueError("If queryValues and referenceValues are not provided, then pre-scattered quantities must be provided for the SPH operation.")
        if queryValues is not None and referenceValues is not None and preScatteredQuantities is not None:
            raise ValueError("Pre-scattered quantities should not be provided if queryValues and referenceValues are already provided, as they are redundant in this case.")
        if preScatteredQuantities is not None and operationProperties.gradientMode != GradientScheme.Naive:
            raise ValueError("Pre-scattered quantities only support the naive scheme as they are meant to provide pre-computed neighbor-level quantities for custom kernels that may not be compatible with the standard gradient schemes. If using pre-scattered quantities, the gradientMode must be set to Naive.")
        if preScatteredQuantities is not None:
            raise NotImplementedError(
                "Pre-scattered quantities are no longer supported by any SPH operator: no "
                "caller in this repo relies on them and they interacted badly with the "
                "state-aware autograd bridge. Pass queryValues/referenceValues instead."
            )

        crkRoles = crkState if isinstance(crkState, tuple) else (crkState,)
        if crkState is not None and any(s.gradA is None or s.gradB is None for s in crkRoles) and operation in (WarpOperation.Gradient, WarpOperation.Divergence, WarpOperation.Curl):
            raise ValueError("CRK gradient correction A and B tensors must be provided if useCRK is True and the operation is Gradient, Divergence, or Curl.")

        if operation == WarpOperation.Interpolate:
            if referenceValues is None:
                raise ValueError("referenceValues must be provided for the interpolation computation.")
            return _computeSPHInterpolant_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency, referenceValues,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                crkState=crkState,
            )
        elif operation == WarpOperation.Gradient:
            if queryValues is None or referenceValues is None:
                raise ValueError("queryValues and referenceValues must be provided for the gradient computation.")
            return _computeSPHGradient_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency, queryValues, referenceValues,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
            )
        elif operation == WarpOperation.Divergence:
            if queryValues is None or referenceValues is None:
                raise ValueError("queryValues and referenceValues must be provided for the divergence computation.")
            return _computeSPHDivergence_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency, queryValues, referenceValues,
                consistentDivergence=consistentDivergence,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
            )
        elif operation == WarpOperation.Curl:
            if queryValues is None or referenceValues is None:
                raise ValueError("queryValues and referenceValues must be provided for the curl computation.")
            return _computeSPHCurl_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency, queryValues, referenceValues,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
            )
        elif operation == WarpOperation.Laplacian:
            if queryValues is None or referenceValues is None:
                raise ValueError("queryValues and referenceValues must be provided for the laplacian computation.")
            return _computeSPHLaplacian_stateBackend(
                queryParticles, referenceParticles, domain, operationProperties,
                adjacency, queryValues, referenceValues,
                queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
                crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
            )
        else:
            raise ValueError("Unsupported SPH operation: {}".format(operation))


# Only operators that consume field values accept field tangent arguments.
# A value-only relaunch for Density or Covariance would ignore the direction.
_VALUE_JVP_OPERATIONS = (
    WarpOperation.Interpolate, WarpOperation.Gradient, WarpOperation.Divergence,
    WarpOperation.Curl, WarpOperation.Laplacian,
)

_GEOMETRY_JVP_OPERATIONS = (
    WarpOperation.Density, WarpOperation.Interpolate, WarpOperation.Gradient,
    WarpOperation.Divergence, WarpOperation.Curl, WarpOperation.Laplacian,
    WarpOperation.Covariance,
)

# Correction support is checked independently for CRK and renormalization.
_CRK_GEOMETRY_JVP_OPERATIONS = (
    WarpOperation.Gradient, WarpOperation.Divergence, WarpOperation.Curl, WarpOperation.Laplacian,
)

_RENORM_GEOMETRY_JVP_OPERATIONS = (
    WarpOperation.Gradient, WarpOperation.Divergence, WarpOperation.Curl, WarpOperation.Laplacian,
)

# These Laplacian estimators read the corrected kernel gradient. Naive uses
# the analytic second derivative of the radial kernel.
_LAPLACIAN_CORRECTION_SCHEMES = (
    LaplacianScheme.Brookshaw, LaplacianScheme.Dot, LaplacianScheme.Default,
)

# These kernels accumulate field and geometry tangents in the same neighbor
# loop, reusing the primal coefficients and corrected gradient.
_FUSED_VALUE_JVP_OPERATIONS = (
    WarpOperation.Interpolate, WarpOperation.Gradient, WarpOperation.Divergence,
    WarpOperation.Curl, WarpOperation.Laplacian,
)

# Density and Covariance use the separate geometry dispatches below.
_GEOMETRY_JVP_DISPATCH = {
    WarpOperation.Interpolate: computeSPHInterpolateGeometryJVP,
    WarpOperation.Gradient: computeSPHGradientGeometryJVP,
    WarpOperation.Divergence: computeSPHDivergenceGeometryJVP,
    WarpOperation.Curl: computeSPHCurlGeometryJVP,
    # The Laplacian dispatcher selects the formula by laplacianMode.
    WarpOperation.Laplacian: computeSPHLaplacianGeometryJVP,
}


def warpOperationJVP(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    tangentQueryValues: Optional[torch.Tensor] = None, tangentReferenceValues: Optional[torch.Tensor] = None,
    queryTangentState: Optional[ParticleTangentState] = None, referenceTangentState: Optional[ParticleTangentState] = None,
    queryValues: Optional[torch.Tensor] = None, referenceValues: Optional[torch.Tensor] = None,
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    tangentQueryVolumes: Optional[torch.Tensor] = None, tangentReferenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyListWarp, CompactHashMap]] = None, # if none a datastructure is created, same as warpOperation
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    crkTangentState: Optional[CRKTangentState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor, RenormalizationState]] = None,
    renormalizationTangentState: Optional[RenormalizationTangentState] = None,
    consistentDivergence: bool = False,
):
    """Return the sum of the supplied field and geometry directional products.

    Omitted directions are zero. Query and reference roles have independent
    directions, including for self neighborhoods. An explicit adjacency list,
    a compact hash map, or implicit search can supply the neighbors.

    With Warp operators, Interpolate, Gradient, Divergence, Curl and Laplacian
    are linear in their field values. Their field derivatives use those same
    primal coefficients, and geometry derivatives hold the field values fixed.
    Interpolate uses reference values only. Density accepts position, support
    and reference mass directions. Plain Covariance also accepts density
    directions. Density and Covariance have no field value input.

    Reference volumes replace the reference mass/density weights in the
    operators that accept them, including Covariance. A reference volume
    tangent requires primal reference volumes. Geometry products reject
    query-side volume directions and grad-h corrections where applicable.

    Gradient, Divergence, Curl and the Brookshaw, Dot and Default Laplacians
    accept CRK and renormalization states and their tangents. Omit a correction
    direction to hold that correction fixed. When both corrections are given,
    CRK is applied before renormalization. The Naive Laplacian uses a radial
    kernel second derivative and does not consume the corrected gradient.

    Warp geometry Curl is 2D. The geometry product for Divergence excludes
    divergenceDotMode and consistentDivergence, and Laplacian excludes
    positiveDivergence.
    """
    if renormalizationState is not None and not isinstance(renormalizationState, RenormalizationState):
        if isinstance(renormalizationState, torch.Tensor):
            renormalizationState = RenormalizationState(renormalizationMatrices=renormalizationState)
        else:
            raise ValueError("Invalid type for renormalizationState: {}. Must be either RenormalizationState or torch.Tensor.".format(type(renormalizationState)))

    if OPERATORS == "native":
        arguments=locals().copy()
        from .coreOperations.native.nt_jvp import warpOperationJVP as nativeJVP
        return nativeJVP(**arguments)
    geometryTangentArgs = {
        "queryTangentState.positions": queryTangentState.positions if queryTangentState is not None else None,
        "referenceTangentState.positions": referenceTangentState.positions if referenceTangentState is not None else None,
        "queryTangentState.supports": queryTangentState.supports if queryTangentState is not None else None,
        "referenceTangentState.supports": referenceTangentState.supports if referenceTangentState is not None else None,
        "queryTangentState.masses": queryTangentState.masses if queryTangentState is not None else None,
        "referenceTangentState.masses": referenceTangentState.masses if referenceTangentState is not None else None,
        "queryTangentState.densities": queryTangentState.densities if queryTangentState is not None else None,
        "referenceTangentState.densities": referenceTangentState.densities if referenceTangentState is not None else None,
    }
    providedGeometryTangents = [name for name, value in geometryTangentArgs.items() if value is not None]
    if operationProperties.operation in (*_VALUE_JVP_OPERATIONS, WarpOperation.Covariance):
        # Correction-only products use the same geometry launcher,
        # including ordinary forward AD through a field-only JVP relaunch.
        correctionTangents = {"tangentReferenceVolumes": tangentReferenceVolumes}
        for name in ("A", "B", "gradA", "gradB"):
            correctionTangents["crkTangentState." + name] = getattr(crkTangentState, name, None)
        correctionTangents["renormalizationTangentState.renormalizationMatrices"] = getattr(
            renormalizationTangentState, "renormalizationMatrices", None)
        providedGeometryTangents.extend(name for name, value in correctionTangents.items() if value is not None)
    if operationProperties.operation in _VALUE_JVP_OPERATIONS and (
        tangentQueryValues is not None or tangentReferenceValues is not None
    ):
        from .coreOperations._jvpFields import field_directions
        reference = referenceParticles if referenceParticles is not None else queryParticles
        tangentQueryValues, tangentReferenceValues = field_directions(
            len(queryParticles.positions), len(reference.positions), queryValues, referenceValues,
            tangentQueryValues, tangentReferenceValues)
    # Local aliases so the rest of this function's scope-boundary checks and
    # dispatch-argument assembly below stay unchanged field-for-field --
    # only the two dataclass call sites (Density, the five value-having
    # operators) need to know about the bundled ParticleTangentState shape.
    tangentQueryPositions = queryTangentState.positions if queryTangentState is not None else None
    tangentQuerySupports = queryTangentState.supports if queryTangentState is not None else None
    tangentQueryMasses = queryTangentState.masses if queryTangentState is not None else None
    tangentQueryDensities = queryTangentState.densities if queryTangentState is not None else None
    tangentReferencePositions = referenceTangentState.positions if referenceTangentState is not None else None
    tangentReferenceSupports = referenceTangentState.supports if referenceTangentState is not None else None
    tangentReferenceMasses = referenceTangentState.masses if referenceTangentState is not None else None
    tangentReferenceDensities = referenceTangentState.densities if referenceTangentState is not None else None

    if providedGeometryTangents:
        if operationProperties.operation not in _GEOMETRY_JVP_OPERATIONS:
            raise NotImplementedError(
                f"warpOperationJVP: geometry JVP tangent argument(s) {providedGeometryTangents} are not "
                f"implemented for {operationProperties.operation} yet -- "
                "warpier_forward_mode_plan.md Phase 4 / warpier_tier2_operators_plan.md "
                "cover only Density and the five value-having operators."
            )

        if adjacency is None:
            # Match the primal path's implicit compact hash map.
            referencePositionsForHash = referenceParticles.positions if referenceParticles is not None else queryParticles.positions
            referenceSupportsForHash = referenceParticles.supports if referenceParticles is not None else queryParticles.supports
            adjacency = buildCompactHashMap(
                queryParticles.positions, referencePositionsForHash,
                queryParticles.supports, referenceSupportsForHash,
                periodicity=domain.periodic,
                domainDescription=domain,
                mode=SupportScheme.SuperSymmetric,
            )

        if operationProperties.operation is WarpOperation.Density:
            isDensityGeometryOnlyCase = (
                tangentQueryValues is None and tangentReferenceValues is None
                and tangentQueryMasses is None and tangentQueryDensities is None and tangentReferenceDensities is None
            )
            if not isDensityGeometryOnlyCase:
                raise NotImplementedError(
                    f"warpOperationJVP: geometry JVP tangent argument(s) {providedGeometryTangents} are not "
                    f"implemented for {operationProperties.operation} yet -- "
                    "warpier_forward_mode_plan.md Phase 4 implements only Density's "
                    "position/support/(reference-side) mass tangent so far."
                )
            nQuery = queryParticles.positions.shape[0]
            zeroPositions = lambda n: torch.zeros((n, domain.dim), device=queryParticles.positions.device, dtype=queryParticles.positions.dtype)
            return computeSPHDensityGeometryJVP(
                queryParticles, domain, operationProperties.kernel, operationProperties.supportMode, adjacency,
                operationMode=operationProperties.operationMode,
                queryTangentState=ParticleTangentState(
                    positions=tangentQueryPositions if tangentQueryPositions is not None else zeroPositions(nQuery),
                    supports=tangentQuerySupports,
                    masses=tangentQueryMasses,
                ),
                referenceParticles=referenceParticles,
                referenceTangentState=ParticleTangentState(
                    positions=tangentReferencePositions,
                    supports=tangentReferenceSupports,
                    masses=tangentReferenceMasses,
                ),
            )

        if operationProperties.operation is WarpOperation.Covariance:
            # Renormalization uses this same plain covariance geometry derivative.
            if gradHState is not None:
                raise NotImplementedError(
                    "warpOperationJVP: Covariance's geometry JVP does not support gradHState "
                    "-- grad-h coupling is out of scope entirely (no consumer exists)."
                )
            if crkState is not None or crkTangentState is not None:
                raise NotImplementedError(
                    "warpOperationJVP: Covariance's geometry JVP does not support CRK correction "
                    "-- computeCovarianceGeometryJVP is deliberately plain/uncorrected "
                    "(wp_covarianceJVP.py's module docstring); renorm.py's own internal "
                    "covariance call never passes crkState either."
                )
            if renormalizationState is not None or renormalizationTangentState is not None:
                raise NotImplementedError(
                    "warpOperationJVP: Covariance's geometry JVP does not support gradient-"
                    "renormalization correction -- computeCovarianceGeometryJVP is deliberately "
                    "plain/uncorrected (wp_covarianceJVP.py's module docstring)."
                )
            if tangentQueryValues is not None or tangentReferenceValues is not None:
                raise NotImplementedError(
                    "warpOperationJVP: Covariance has no queryValues/referenceValues input -- a "
                    "value tangent has nothing to apply to (same shape as Density)."
                )
            if queryVolumes is not None or tangentQueryVolumes is not None:
                raise NotImplementedError(
                    "warpOperationJVP: geometry JVP does not support queryVolumes/tangentQueryVolumes "
                    "-- no derived formula ever reads correctionData.queryVolumes[i], only "
                    ".referenceVolumes[j] (`warpier_tier2_correction_jvp_plan.md` phase b)."
                )
            if tangentReferenceVolumes is not None and referenceVolumes is None:
                raise ValueError(
                    "warpOperationJVP: tangentReferenceVolumes requires referenceVolumes -- there is "
                    "no apparent-volume tangent to take without an apparent-volume primal value to "
                    "perturb."
                )
            if tangentQueryMasses is not None:
                raise NotImplementedError(
                    "warpOperationJVP: Covariance's geometry JVP has no query-mass term "
                    "(wp_covariance.py never reads iPtcl.mass)."
                )
            nQuery = queryParticles.positions.shape[0]
            zeroPositions = lambda n: torch.zeros((n, domain.dim), device=queryParticles.positions.device, dtype=queryParticles.positions.dtype)
            return computeCovarianceGeometryJVP(
                queryParticles, domain, operationProperties.kernel, operationProperties.supportMode, adjacency,
                operationMode=operationProperties.operationMode,
                queryTangentState=ParticleTangentState(
                    positions=tangentQueryPositions if tangentQueryPositions is not None else zeroPositions(nQuery),
                    supports=tangentQuerySupports,
                    masses=None,
                    densities=tangentQueryDensities,
                ),
                referenceParticles=referenceParticles,
                referenceTangentState=ParticleTangentState(
                    positions=tangentReferencePositions,
                    supports=tangentReferenceSupports,
                    masses=tangentReferenceMasses,
                    densities=tangentReferenceDensities,
                ),
                referenceVolumes=referenceVolumes,
                tangentReferenceVolumes=tangentReferenceVolumes,
            )

        # Check the geometry scope before dispatching the field operators.
        if gradHState is not None:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP does not support gradHState -- grad-h coupling is "
                "out of scope entirely (no consumer exists)."
            )
        if renormalizationState is not None and operationProperties.operation not in _RENORM_GEOMETRY_JVP_OPERATIONS:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP renormalization tangent support is implemented for "
                "Gradient/Divergence/Curl/Laplacian(Brookshaw/Dot/Default) only "
                "(warpier_tier2_correction_jvp_plan.md phases (d)/(f), follow-up 2026-08-21)."
            )
        if (
            renormalizationState is not None
            and operationProperties.operation is WarpOperation.Laplacian
            and operationProperties.laplacianMode not in _LAPLACIAN_CORRECTION_SCHEMES
        ):
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP renormalization tangent support for Laplacian is "
                "implemented for LaplacianScheme.Brookshaw/Dot/Default only "
                "(warpier_tier2_correction_jvp_plan.md phase (f), Dot/Default follow-up 2026-08-21) "
                "-- Naive stays out of scope (its estimator never consumes the corrected "
                "kernelGradient at all, so there is no formula for renormalization to correct)."
            )
        if renormalizationTangentState is not None and renormalizationState is None:
            raise ValueError(
                "warpOperationJVP: renormalizationTangentState requires renormalizationState -- "
                "there is no renormalization correction tangent to take without a renormalization "
                "correction to perturb."
            )
        if crkState is not None and operationProperties.operation not in _CRK_GEOMETRY_JVP_OPERATIONS:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP CRK tangent support is implemented for "
                "Gradient/Divergence/Curl/Laplacian(Brookshaw/Dot/Default) only "
                "(warpier_tier2_correction_jvp_plan.md phases (c)/(e), follow-up 2026-08-21)."
            )
        if (
            crkState is not None
            and operationProperties.operation is WarpOperation.Laplacian
            and operationProperties.laplacianMode not in _LAPLACIAN_CORRECTION_SCHEMES
        ):
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP CRK tangent support for Laplacian is implemented "
                "for LaplacianScheme.Brookshaw/Dot/Default only (warpier_tier2_correction_jvp_plan.md "
                "phase (e), Dot/Default follow-up 2026-08-21) -- Naive stays out of scope (its "
                "estimator never consumes the corrected kernelGradient at all, so there is no "
                "formula for CRK to correct)."
            )
        if crkTangentState is not None and crkState is None:
            raise ValueError(
                "warpOperationJVP: crkTangentState requires crkState -- there is no CRK "
                "correction tangent to take without a CRK correction to perturb."
            )
        if queryVolumes is not None or tangentQueryVolumes is not None:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP does not support queryVolumes/tangentQueryVolumes "
                "-- no derived formula ever reads correctionData.queryVolumes[i], only "
                ".referenceVolumes[j] (`warpier_tier2_correction_jvp_plan.md` phase b)."
            )
        if tangentReferenceVolumes is not None and referenceVolumes is None:
            raise ValueError(
                "warpOperationJVP: tangentReferenceVolumes requires referenceVolumes -- there is "
                "no apparent-volume tangent to take without an apparent-volume primal value to "
                "perturb."
            )
        if tangentQueryMasses is not None:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP does not support tangentQueryMasses for "
                "value-having operators -- no derived formula has an m_i term."
            )
        if operationProperties.operation is WarpOperation.Divergence and (
            operationProperties.divergenceDotMode or consistentDivergence
        ):
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP Divergence does not support divergenceDotMode "
                "or consistentDivergence -- neither is in the derived math."
            )
        if operationProperties.operation is WarpOperation.Curl and domain.dim != 2:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP Curl is only implemented for domain.dim == 2 "
                "-- 1D and 3D are both undecided by the spike."
            )
        if operationProperties.operation is WarpOperation.Laplacian and operationProperties.positiveDivergence:
            raise NotImplementedError(
                "warpOperationJVP: geometry JVP Laplacian does not support "
                "positiveDivergence -- positiveDotProduct's extra term isn't in any "
                "of the four derived laplacianMode formulas."
            )

        dispatchFn = _GEOMETRY_JVP_DISPATCH.get(operationProperties.operation)
        if dispatchFn is None:
            raise NotImplementedError(
                f"warpOperationJVP: geometry JVP tangent argument(s) {providedGeometryTangents} are not "
                f"implemented for {operationProperties.operation} yet -- "
                "warpier_tier2_operators_plan.md hasn't landed this operator."
            )
        nQuery = queryParticles.positions.shape[0]
        zeroPositions = lambda n: torch.zeros((n, domain.dim), device=queryParticles.positions.device, dtype=queryParticles.positions.dtype)
        # Kernels use only the geometry directions their formulas consume.
        queryTangentStateForDispatch = ParticleTangentState(
            positions=tangentQueryPositions if tangentQueryPositions is not None else zeroPositions(nQuery),
            supports=tangentQuerySupports,
            masses=tangentQueryMasses,
            densities=tangentQueryDensities,
        )
        dispatchKwargs = dict(
            operationMode=operationProperties.operationMode,
            referenceParticles=referenceParticles,
            referenceTangentState=ParticleTangentState(
                positions=tangentReferencePositions,
                supports=tangentReferenceSupports,
                masses=tangentReferenceMasses,
                densities=tangentReferenceDensities,
            ),
            queryValues=queryValues,
            referenceValues=referenceValues,
            referenceVolumes=referenceVolumes,
            tangentReferenceVolumes=tangentReferenceVolumes,
        )
        # Laplacian's field coefficients also depend on gradientMode.
        if operationProperties.operation in (WarpOperation.Gradient, WarpOperation.Divergence,
                                              WarpOperation.Curl, WarpOperation.Laplacian):
            dispatchKwargs["gradientMode"] = operationProperties.gradientMode
        if operationProperties.operation is WarpOperation.Laplacian:
            dispatchKwargs["laplacianMode"] = operationProperties.laplacianMode
        # Naive's own computeSPHLaplacianNaiveGeometryJVP takes neither
        # crkState/crkTangentState nor renormalizationState/renormalizationTangentState
        # (out of scope, enforced above -- its estimator never consumes the corrected
        # kernelGradient) -- only pass these through for the operators/schemes that
        # actually accept them, rather than relying on every callee to silently ignore
        # an unsupported kwarg.
        if operationProperties.operation in (WarpOperation.Gradient, WarpOperation.Divergence, WarpOperation.Curl) or (
            operationProperties.operation is WarpOperation.Laplacian
            and operationProperties.laplacianMode in _LAPLACIAN_CORRECTION_SCHEMES
        ):
            dispatchKwargs["crkState"] = crkState
            dispatchKwargs["crkTangentState"] = crkTangentState
            dispatchKwargs["renormalizationState"] = renormalizationState
            dispatchKwargs["renormalizationTangentState"] = renormalizationTangentState

        # Pass field directions to kernels that combine both contributions.
        fusedValueJVP = (
            operationProperties.operation in _FUSED_VALUE_JVP_OPERATIONS
            and (tangentQueryValues is not None or tangentReferenceValues is not None)
        )
        if fusedValueJVP:
            # Interpolate has no queryValues (fi) term at all -- its own
            # computeSPHInterpolateGeometryJVP declares no tangentQueryValues
            # parameter to match (same shape as its primal warpOperation
            # branch, which never reads queryValues either).
            if operationProperties.operation is not WarpOperation.Interpolate:
                dispatchKwargs["tangentQueryValues"] = tangentQueryValues
            dispatchKwargs["tangentReferenceValues"] = tangentReferenceValues

        geometryResult = dispatchFn(
            queryParticles, domain, operationProperties.kernel, operationProperties.supportMode, adjacency,
            queryTangentStateForDispatch,
            **dispatchKwargs,
        )

        if tangentQueryValues is None and tangentReferenceValues is None:
            return geometryResult

        if fusedValueJVP:
            return geometryResult

        # Add the field-only relaunch when the geometry kernel does not fuse it.
        valueResult = warpOperation(
            queryParticles, operationProperties, domain,
            queryValues=tangentQueryValues, referenceValues=tangentReferenceValues,
            queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
            adjacency=adjacency, referenceParticles=referenceParticles,
            crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
            consistentDivergence=consistentDivergence,
        )
        return geometryResult + valueResult

    if operationProperties.operation not in _VALUE_JVP_OPERATIONS:
        raise NotImplementedError(
            f"warpOperationJVP: value JVP is only defined for operators with a "
            f"queryValues/referenceValues input ({[op.name for op in _VALUE_JVP_OPERATIONS]}); "
            f"{operationProperties.operation} has none."
        )

    return warpOperation(
        queryParticles, operationProperties, domain,
        queryValues=tangentQueryValues, referenceValues=tangentReferenceValues,
        queryVolumes=queryVolumes, referenceVolumes=referenceVolumes,
        adjacency=adjacency, referenceParticles=referenceParticles,
        crkState=crkState, gradHState=gradHState, renormalizationState=renormalizationState,
        consistentDivergence=consistentDivergence,
    )


def warpOperationHVP(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    tangentQueryPositions: torch.Tensor,
    adjacency: Optional[Union[AdjacencyListWarp, CompactHashMap]] = None,
    referenceParticles: Optional[ParticleState] = None,
    tangentReferencePositions: Optional[torch.Tensor] = None,
):
    """Apply the Density position Hessian to the supplied directions.

    The Warp path uses an explicit second-order kernel on adjacency lists.
    See `coreOperations/wp_densityHVP.py` for the nested AD limitations.
    """
    if OPERATORS == "native":
        from .coreOperations.native.nt_density_hvp import warpOperationHVP as nativeHVP
        return nativeHVP(queryParticles,operationProperties,domain,tangentQueryPositions,
            adjacency,referenceParticles,tangentReferencePositions)
    if operationProperties.operation is not WarpOperation.Density:
        raise NotImplementedError(
            f"warpOperationHVP: only Density's position Hessian is implemented "
            f"so far ({operationProperties.operation} is not); "
            "warpier_forward_mode_plan.md Phase 4 Step 3."
        )
    if not isinstance(adjacency, AdjacencyList):
        raise NotImplementedError(
            "warpOperationHVP: Density's Hessian-vector product needs the "
            f"torch-facing AdjacencyList (.paddedI/.paddedJ neighbor pairs, what "
            f"buildVerletList returns), not {type(adjacency)} -- grid/"
            "CompactHashMap traversal is not implemented here."
        )
    return computeSPHDensityPositionHVP(
        queryParticles, domain, operationProperties.kernel, operationProperties.supportMode, adjacency,
        operationMode=operationProperties.operationMode,
        tangentQueryPositions=tangentQueryPositions,
        referenceParticles=referenceParticles,
        tangentReferencePositions=tangentReferencePositions,
    )


from ._operation_flat import sphOperation_warp


__all__ = [
    "sphOperation_warp",
    "warpOperation",
    "warpOperationJVP",
    "warpOperationHVP",
]
