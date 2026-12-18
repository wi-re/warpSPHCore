"""Shared sparse fixture and repeatability checks for explicit products."""

import torch


def strided_sparse_inputs(graph, values, index_dtype, offset_dtype):
    """Install a CSR prefix gap, duplicate edge and empty row, then stride the inputs."""
    device = values[0].device
    graph.paddedJ = torch.tensor([-1, -1, 0, 2, 2, -1, -1], device=device, dtype=index_dtype)
    graph.numNeighbors = torch.tensor([3, 0], device=device, dtype=torch.int32)
    graph.edgeOffsets = torch.tensor([2, 6], device=device, dtype=offset_dtype)

    strided = []
    for value in values:
        storage = torch.empty((*value.shape, 2), device=value.device, dtype=value.dtype)
        storage[..., 0] = value.detach()
        strided.append(storage[..., 0].requires_grad_(value.requires_grad))
    return tuple(strided)


def assert_deterministic_reverse(native, values, reference, *, tolerance):
    inputs = [value for value in values if value.requires_grad]
    seed = torch.linspace(
        -.3, .7, reference.numel(), device=reference.device, dtype=reference.dtype,
    ).reshape_as(reference)
    wanted = torch.autograd.grad(reference, inputs, seed, allow_unused=True)
    prior = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for attempt in range(3):
            output = native(*values)
            bars = torch.autograd.grad(output, inputs, seed, allow_unused=True)
            for actual, expected, value in zip(bars, wanted, inputs):
                torch.testing.assert_close(
                    torch.zeros_like(value) if actual is None else actual,
                    torch.zeros_like(value) if expected is None else expected,
                    rtol=tolerance, atol=tolerance,
                )
            if attempt == 0:
                first = bars
            else:
                for initial, actual in zip(first, bars):
                    if initial is not None:
                        torch.testing.assert_close(initial, actual, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(prior)
