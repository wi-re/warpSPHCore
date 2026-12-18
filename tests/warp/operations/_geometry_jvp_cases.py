"""Shared CPU float32 particle fixtures for the geometry JVP tests."""

import torch

from warpSPHCore import DomainDescription, OperationProperties, ParticleState, warpOperation
from warpSPHCore.enumTypes import KernelFunctions, OperationDirection, SupportScheme, WarpOperation

DEVICE = torch.device("cpu")
DTYPE = torch.float32
KERNEL = KernelFunctions.Wendland2


def _make_domain(dim: int, margin: float = 10.0) -> DomainDescription:
    return DomainDescription(
        min=torch.tensor([-margin] * dim, dtype=DTYPE, device=DEVICE),
        max=torch.tensor([margin] * dim, dtype=DTYPE, device=DEVICE),
        periodic=torch.tensor([False] * dim, device=DEVICE),
        dim=dim,
    )


def _line_case(n: int = 7, xmin: float = -1.0, xmax: float = 1.0):
    positions = torch.linspace(xmin, xmax, n, dtype=DTYPE, device=DEVICE).unsqueeze(-1)
    spacing = (xmax - xmin) / max(n - 1, 1)
    h = max(2.5 * spacing, 1e-3)
    # Uniform supports can give Gather, Scatter, MeanSymmetric and
    # KernelMeanSymmetric identical results and hide incorrect scheme dispatch.
    supports = torch.full((n,), h, dtype=DTYPE, device=DEVICE)
    supports = supports * (1.0 + 0.15 * torch.linspace(-1, 1, n, dtype=DTYPE))
    masses = torch.full((n,), 1.0, dtype=DTYPE, device=DEVICE)
    return positions, supports, masses


def _grid_case_2d(n_per_side: int = 3, spacing: float = 0.4):
    coords = torch.linspace(
        -(n_per_side - 1) / 2 * spacing, (n_per_side - 1) / 2 * spacing,
        n_per_side, dtype=DTYPE, device=DEVICE,
    )
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    positions = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    n = positions.shape[0]
    h = max(2.5 * spacing, 1e-3)
    supports = torch.full((n,), h, dtype=DTYPE, device=DEVICE) * (1.0 + 0.15 * torch.linspace(-1, 1, n, dtype=DTYPE))
    masses = torch.full((n,), 1.0, dtype=DTYPE, device=DEVICE)
    return positions, supports, masses


def _densities_for(positions, supports, masses, kinds, domain, adjacency):
    p = ParticleState(positions=positions, supports=supports, masses=masses, densities=None, kinds=kinds)
    props = OperationProperties(
        kernel=KERNEL, operation=WarpOperation.Density,
        supportMode=SupportScheme.Gather, operationMode=OperationDirection.AllToAll,
    )
    return warpOperation(p, props, domain, adjacency=adjacency).detach()
