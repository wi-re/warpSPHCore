"""Build gradient-renormalization matrices from the covariance operator.

The covariance launch returns its own neighbor counts for explicit adjacency,
a compact hash map, or implicit search. Rows with fewer than `dim + 2`
neighbors are replaced by the identity before the pseudo-inverse.
"""

from __future__ import annotations

import torch
from dataclasses import replace
from typing import Optional, Union, Tuple
from .profiling import record_function

from .enumTypes import WarpOperation

from .dataTypes import *

from ._backend import BACKEND
if BACKEND == 'native':
    from .native.api import warpOperation
    from .coreOperations.native.nt_renormalization import computeCovarianceGeometryJVP
else:
    from .operations import warpOperation
    from .coreOperations.wp_covarianceJVP import computeCovarianceGeometryJVP
from .pinv import pinv_warp
from .pinv.symmetric import _symmetric_pinv_jvp


def computeRenormalizationMatrices_(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("[warpSPH] - Renorm - Compute Covariance"):
        # Callers can reuse their operation properties for the corrected operator.
        covarianceProperties = replace(operationProperties, operation=WarpOperation.Covariance)
        C, num_nbrs = warpOperation(
            queryParticles, covarianceProperties, domain,
            queryVolumes = queryVolumes, referenceVolumes = referenceVolumes,
            adjacency = adjacency,
            referenceParticles = referenceParticles,
            crkState = crkState,
            gradHState = gradHState,
            renormalizationState = renormalizationState,
            covarianceReturnNumNeighbors = True
        )
    with record_function("[warpSPH] - Renorm - Covariance Postprocess"):
        queryPositions = queryParticles.positions
        dim = queryPositions.shape[1]
        dtype = C.dtype
        device = queryPositions.device

        # A low-neighbor row uses the constant identity, so its tangent is zero.
        # torch.where also avoids the host readbacks of torch.any and Boolean indexing.
        lowNbrMask = num_nbrs < dim + 2
        identity = torch.eye(dim, dtype = dtype, device = device)
        C = torch.where(lowNbrMask.view(-1, 1, 1), identity.unsqueeze(0), C)

    with record_function("[warpSPH] - Renorm - Pseudo Inverse"):
        # Plain radial-kernel covariance is symmetric. Corrected gradients can
        # produce a general matrix, so preserve their existing inverse path.
        L, eigVals = pinv_warp(C, num_nbrs, symmetric=(
            crkState is None and gradHState is None and renormalizationState is None))

    return C, eigVals, L


def computeRenormalizationMatrices(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
  returnEigVals: bool = True
):
    with record_function("[warpSPH] - computeRenormalizationMatrices"):
        C, eigVals, L = computeRenormalizationMatrices_(
            queryParticles, operationProperties, domain,
            queryVolumes = queryVolumes, referenceVolumes = referenceVolumes,
            adjacency = adjacency,
            referenceParticles = referenceParticles,
            crkState = crkState,
            gradHState = gradHState,
            renormalizationState = renormalizationState,
        )

        if returnEigVals:
            return C, eigVals, RenormalizationState(renormalizationMatrices = L)
        else:
            return RenormalizationState(renormalizationMatrices = L)


def computeRenormalizationMatricesJVP(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryTangentState: 'ParticleTangentState',

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    tangentReferenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    referenceParticles: Optional[ParticleState] = None,
    referenceTangentState: Optional['ParticleTangentState'] = None,
    returnEigVals: bool = True,
):
    """Return the plain renormalization state and its geometry tangent.

    The covariance tangent vanishes on low-neighbor rows. The derivative of
    the symmetric pseudo-inverse includes retained/discarded subspace
    rotation at partial rank. It is valid for a fixed retained set.
    CRK and grad-h inputs are outside this covariance JVP. Downstream
    operators may combine its result with independently constructed CRK terms.

    Return `(C, eigVals, RenormalizationState, RenormalizationTangentState)`,
    or just the two states if `returnEigVals=False`.
    """
    with record_function("[warpSPH] - computeRenormalizationMatricesJVP"):
        C, eigVals, L = computeRenormalizationMatrices_(
            queryParticles, operationProperties, domain,
            queryVolumes = queryVolumes, referenceVolumes = referenceVolumes,
            adjacency = adjacency,
            referenceParticles = referenceParticles,
        )

        with record_function("[warpSPH] - RenormJVP - Compute Covariance Neighbor Counts"):
            # The primal renormalization result does not expose its neighbor counts.
            covarianceProperties = replace(operationProperties, operation=WarpOperation.Covariance)
            _, num_nbrs = warpOperation(
                queryParticles, covarianceProperties, domain,
                queryVolumes = queryVolumes, referenceVolumes = referenceVolumes,
                adjacency = adjacency,
                referenceParticles = referenceParticles,
                covarianceReturnNumNeighbors = True,
            )

        with record_function("[warpSPH] - RenormJVP - Covariance JVP"):
            dC_raw = computeCovarianceGeometryJVP(
                queryParticles, domain, operationProperties.kernel, operationProperties.supportMode, adjacency,
                operationMode=operationProperties.operationMode,
                queryTangentState=queryTangentState,
                referenceParticles=referenceParticles, referenceTangentState=referenceTangentState,
                referenceVolumes=referenceVolumes, tangentReferenceVolumes=tangentReferenceVolumes,
            )

        with record_function("[warpSPH] - RenormJVP - Pseudo Inverse Derivative"):
            dim = queryParticles.positions.shape[1]
            lowNbrMask = (num_nbrs < dim + 2).view(-1, 1, 1)
            dC = torch.where(lowNbrMask, torch.zeros_like(dC_raw), dC_raw)
            dL = _symmetric_pinv_jvp(C, L, dC)

        if returnEigVals:
            return C, eigVals, RenormalizationState(renormalizationMatrices=L), RenormalizationTangentState(renormalizationMatrices=dL)
        else:
            return RenormalizationState(renormalizationMatrices=L), RenormalizationTangentState(renormalizationMatrices=dL)


__all__ = [
    "computeRenormalizationMatrices",
    "computeRenormalizationMatricesJVP",
]
