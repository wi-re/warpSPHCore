"""A singleton output accepts both Torch's sum adjoint and a reusable seed."""

import math

import torch
import warp as wp

from warpSPHCore import (
    AdjacencyList,
    DomainDescription,
    KernelFunctions,
    OperationProperties,
    ParticleState,
    WarpOperation,
    get_torch_index_dtype,
    get_torch_offset_dtype,
    get_torch_precision,
    launch_kernel,
    scalar_t,
    warpOperation,
    warpWrapper,
)


def _check_backward_seeds(evaluate, inputs, derivative):
    seed = inputs.new_full((1,), 2.5)
    rtol = 32 * torch.finfo(inputs.dtype).eps
    for _ in range(2):
        output = evaluate()
        assert output.shape == (1,)
        (gradient,) = torch.autograd.grad(output, inputs, seed)
        torch.testing.assert_close(gradient, derivative * 2.5, rtol=rtol, atol=0)
        torch.testing.assert_close(seed, inputs.new_full((1,), 2.5), rtol=0, atol=0)

    (gradient,) = torch.autograd.grad(evaluate().sum(), inputs)
    torch.testing.assert_close(gradient, derivative, rtol=rtol, atol=0)


def test_density_singleton_backward_seeds(device):
    q = 1 / 8
    positions = torch.tensor([[q, 0.]], dtype=get_torch_precision(), device=device, requires_grad=True)
    unit = positions.new_ones(1)
    kinds = torch.zeros(1, dtype=torch.int32, device=device)
    query = ParticleState(torch.zeros_like(positions), unit, unit, kinds)
    reference = ParticleState(positions, unit, unit, kinds)
    domain = DomainDescription(positions.new_full((2,), -1), positions.new_full((2,), 1),
                               torch.zeros(2, dtype=torch.bool, device=device), 2)
    adjacency = AdjacencyList(
        None, torch.zeros(1, dtype=get_torch_index_dtype(), device=device),
        torch.ones(1, dtype=torch.int32, device=device),
        torch.zeros(1, dtype=get_torch_offset_dtype(), device=device), 1, 1, numEdges=1,
    )
    properties = OperationProperties(KernelFunctions.Wendland2, WarpOperation.Density)
    # d[(7/pi) * (1-q)^4 * (1+4q)]/dq at unit support and mass.
    derivative = positions.new_tensor([[-(7 / math.pi) * 20 * q * (1 - q)**3, 0.]])
    _check_backward_seeds(
        lambda: warpOperation(query, properties, domain, adjacency=adjacency, referenceParticles=reference),
        positions, derivative,
    )


@wp.kernel
def cubic(x: wp.array(dtype=scalar_t), out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    out[i] = x[i] * x[i] * x[i]


def test_stateless_singleton_backward_seeds(device):
    x = torch.full((1,), 2., dtype=get_torch_precision(), device=device, requires_grad=True)
    _check_backward_seeds(
        lambda: warpWrapper(lambda array: launch_kernel(cubic, 1, scalar_t, array), x),
        x, x.new_full((1,), 12.),
    )
