"""Regular particle fixtures for Warp search and operator checks."""
import torch

from ..dataTypes import DomainDescription
from ..type_config import get_torch_precision
from .support import volumeToSupport


def generateNeighborTestData(nx, targetNumNeighbors, dim, periodic, device):
    """Regular test lattice with floating tensors in the SPH process precision."""
    dtype = get_torch_precision()
    minDomain = torch.tensor([-1] * dim, dtype = dtype, device = device)
    maxDomain = torch.tensor([ 1] * dim, dtype = dtype, device = device)
    periodicity = torch.tensor([periodic] * dim, device = device, dtype = torch.bool)

    extent = maxDomain - minDomain
    shortExtent = torch.min(extent, dim = 0)[0].item()
    dx = (shortExtent / nx)
    h = volumeToSupport(dx**dim, targetNumNeighbors, dim)

    positions = []
    for d in range(dim):
        positions.append(torch.linspace(minDomain[d] + dx / 2, maxDomain[d] - dx / 2, int((extent[d] - dx) / dx) + 1, device = device, dtype=dtype))
    grid = torch.meshgrid(*positions, indexing = 'xy')
    
    positions = torch.stack(grid, dim = -1).reshape(-1,dim).to(device)
    supports = torch.ones(positions.shape[0], device = device, dtype=dtype) * h
    
    domain = DomainDescription(minDomain, maxDomain, periodicity, dim)
    
    return positions, supports, positions.shape[0], domain, dx
