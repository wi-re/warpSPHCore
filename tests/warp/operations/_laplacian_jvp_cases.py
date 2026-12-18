"""Fixtures and reverse-Jacobian reference for the Laplacian JVP tests."""

import torch

from _geometry_jvp_cases import DEVICE, DTYPE, KERNEL, _densities_for, _make_domain
from conftest import stable_seed

from warpSPHCore import (
    OperationProperties,
    ParticleState,
    ParticleTangentState,
    radiusSearchCompactHashMap,
    warpOperation,
    warpOperationJVP,
)
from warpSPHCore.enumTypes import GradientScheme, OperationDirection, SupportScheme, WarpOperation


def laplacian_case(particles, search_mode):
    positions, supports, masses = particles
    domain = _make_domain(dim=positions.shape[1])
    kinds = torch.zeros(positions.shape[0], dtype=torch.int32, device=DEVICE)
    state = ParticleState(positions=positions, supports=supports, masses=masses, densities=None, kinds=kinds)
    adjacency = radiusSearchCompactHashMap(state, domain, mode=search_mode)
    return state, domain, adjacency


def minimal_laplacian_case(particles, laplacian, *, field_shape=()):
    state, domain, adjacency = laplacian_case(particles, SupportScheme.Gather)
    positions, supports, masses, kinds = state.positions, state.supports, state.masses, state.kinds
    densities = _densities_for(positions, supports, masses, kinds, domain, adjacency)
    primal = ParticleState(positions=positions, supports=supports, masses=masses, densities=densities, kinds=kinds)
    props = OperationProperties(
        kernel=KERNEL, operation=WarpOperation.Laplacian,
        supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
        gradientMode=GradientScheme.Symmetric, laplacianMode=laplacian,
    )
    shape = (positions.shape[0], *field_shape)
    query_values = torch.randn(shape, dtype=DTYPE, device=DEVICE)
    reference_values = torch.randn(shape, dtype=DTYPE, device=DEVICE)
    return positions, primal, domain, adjacency, props, query_values, reference_values


def laplacian_jvp_products(case, laplacian, mode, scheme, *, seed_key, field_shape=(), combined=False):
    state, domain, adjacency = case
    positions, supports, masses, kinds = state.positions, state.supports, state.masses, state.kinds
    densities = _densities_for(positions, supports, masses, kinds, domain, adjacency)
    torch.manual_seed(stable_seed(seed_key))
    shape = (positions.shape[0], *field_shape)
    query_values = torch.randn(shape, dtype=DTYPE, device=DEVICE)
    reference_values = torch.randn(shape, dtype=DTYPE, device=DEVICE)
    props = OperationProperties(
        kernel=KERNEL, operation=WarpOperation.Laplacian,
        supportMode=mode, operationMode=OperationDirection.AllToAll,
        gradientMode=scheme, laplacianMode=laplacian,
    )

    def primal_operation(pos, sup, mass, density, qval=query_values, rval=reference_values):
        primal = ParticleState(positions=pos, supports=sup, masses=mass, densities=density, kinds=kinds)
        return warpOperation(primal, props, domain, adjacency=adjacency, queryValues=qval, referenceValues=rval)

    primals = (positions, supports, masses, densities)
    if combined:
        primals += (query_values, reference_values)
    grad_inputs = tuple(value.clone().requires_grad_(True) for value in primals)

    dpos = torch.randn_like(positions)
    dsup = torch.randn_like(supports) * 0.1
    dmass = torch.randn_like(masses)
    ddensity = torch.randn_like(densities) * 0.1
    directions = (dpos, dsup, dmass, ddensity)
    value_tangents = {}
    if combined:
        dqval = torch.randn_like(query_values)
        drval = torch.randn_like(reference_values)
        directions += (dqval, drval)
        value_tangents = dict(tangentQueryValues=dqval, tangentReferenceValues=drval)

    # Contract the primal's reverse-mode Jacobians with the directions in
    # argument order, including value contributions only for a combined JVP.
    jacobian = torch.autograd.functional.jacobian(primal_operation, grad_inputs, vectorize=False)
    out = primal_operation(*grad_inputs).detach()
    reference = torch.zeros(out.numel(), dtype=DTYPE, device=DEVICE)
    for block, direction in zip(jacobian, directions, strict=True):
        reference = reference + block.reshape(out.numel(), -1) @ direction.reshape(-1)

    primal = ParticleState(positions=positions, supports=supports, masses=masses, densities=densities, kinds=kinds)
    assembled = warpOperationJVP(
        primal, props, domain, adjacency=adjacency,
        queryTangentState=ParticleTangentState(positions=dpos, supports=dsup, masses=None, densities=ddensity),
        referenceTangentState=ParticleTangentState(positions=dpos, supports=dsup, masses=dmass, densities=ddensity),
        queryValues=query_values, referenceValues=reference_values,
        **value_tangents,
    )
    return assembled, reference.reshape(out.shape)
