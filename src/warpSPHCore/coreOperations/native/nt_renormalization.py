"""Explicit geometry JVP adapter used by the shared renormalization scaffold."""
from ..._models import OperationProperties
from ...enumTypes import WarpOperation, OperationDirection


def computeCovarianceGeometryJVP(queryParticles,domain,kernel,supportMode,adjacency=None,*,
        operationMode=OperationDirection.AllToAll,queryTangentState=None,
        referenceParticles=None,referenceTangentState=None,referenceVolumes=None,
        tangentReferenceVolumes=None):
    from .nt_jvp import warpOperationJVP
    properties=OperationProperties(kernel,operation=WarpOperation.Covariance,
        supportMode=supportMode,operationMode=operationMode)
    return warpOperationJVP(queryParticles,properties,domain,
        queryTangentState=queryTangentState,referenceTangentState=referenceTangentState,
        referenceParticles=referenceParticles,adjacency=adjacency,
        referenceVolumes=referenceVolumes,tangentReferenceVolumes=tangentReferenceVolumes)
