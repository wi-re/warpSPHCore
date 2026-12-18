"""One-edge boundary inputs with the shared gradient/divergence/curl layout."""

import torch
import warpSPHCore as sph


def one_edge_boundary_values(query, reference, domain, graph, values, delta, role):
    domain.periodic.zero_()
    query.kinds.zero_()
    reference.kinds.zero_()
    device = values[0].device
    graph.paddedJ = torch.tensor([0, 1], device=device, dtype=sph.get_torch_index_dtype())
    graph.numNeighbors = torch.ones(2, device=device, dtype=torch.int32)
    graph.edgeOffsets = torch.arange(2, device=device, dtype=sph.get_torch_offset_dtype())

    values = list(values)
    values[0] = torch.zeros_like(values[0])
    values[0][:, 0] = delta
    values[1] = torch.zeros_like(values[1])
    values[2] = torch.full_like(values[2], .8)
    values[3] = torch.full_like(values[3], .8)

    # The shared product layout stores 20 primals followed by 15 directions.
    values[20] = torch.full_like(values[20], .03)
    values[21] = torch.full_like(values[21], -.02)
    values[22] = values[2] * .03
    values[23] = values[3] * -.02
    if role != "joint":
        active = {
            "support": (22, 23),
            "mass_density": (24, 25, 26),
            "field": (27, 31),
        }.get(role, (28, 29, 30, 32, 33, 34))
        for slot in range(20, 35):
            if slot not in active:
                values[slot] = torch.zeros_like(values[slot])
    return tuple(
        value.detach().clone().requires_grad_(slot not in (5, 6))
        for slot, value in enumerate(values)
    )
