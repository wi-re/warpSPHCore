"""Independent Density position products at the radial value clamp tie."""

from dataclasses import replace
from fractions import Fraction
import math

import pytest
import torch
from torch.autograd import forward_ad
import warp as wp

import warpSPHCore as sph
from warpSPHCore import native


K = sph.KernelFunctions
# Exact shape polynomials with the 2D normalization numerator divided by pi.
# Wendland and Spiky are (1-q)^power times a polynomial in q.
FACTORS = {
    K.Wendland2: (7, 4, (1, 4)),
    K.Wendland4: (9, 6, (1, 6, Fraction(35, 3))),
    K.Wendland6: (Fraction(78, 7), 8, (1, 8, 25, 32)),
    K.Spiky: (10, 3, (1,)),
}
# The cardinal B-spline definitions use weighted truncated powers.
SPLINES = {
    K.CubicSpline: (Fraction(80, 7), 3, ((1, 1), (Fraction(1, 2), -4))),
    K.QuarticSpline: (Fraction(46875, 2398), 4, ((1, 1), (Fraction(3, 5), -5), (Fraction(1, 5), 10))),
    K.QuinticSpline: (Fraction(15309, 478), 5, ((1, 1), (Fraction(2, 3), -6), (Fraction(1, 3), 15))),
}


def _shape_derivative(kernel, q):
    if q >= 1:
        return 0
    if kernel in SPLINES:
        _, power, terms = SPLINES[kernel]
        return -power * sum(weight * max(knot - q, 0)**(power - 1) for knot, weight in terms)
    _, power, coeffs = FACTORS[kernel]
    polynomial = sum(a * q**i for i, a in enumerate(coeffs))
    slope = sum(i * a * q**(i - 1) for i, a in enumerate(coeffs) if i)
    return (1 - q)**(power - 1) * ((1 - q) * slope - power * polynomial)


def _diagonal_adjacency(n, device):
    return sph.AdjacencyList(
        None, torch.arange(n, device=device, dtype=sph.get_torch_index_dtype()),
        torch.ones(n, device=device, dtype=torch.int32),
        torch.arange(n, device=device, dtype=sph.get_torch_offset_dtype()),
        n, n, numEdges=n,
    )


def _state(positions, h):
    return sph.ParticleState(
        positions, positions.new_full((len(positions),), h), positions.new_ones(len(positions)),
        torch.zeros(len(positions), device=positions.device, dtype=torch.int32),
    )


def _domain(positions):
    return sph.DomainDescription(positions.new_full((2,), -2), positions.new_full((2,), 2),
                                 torch.zeros(2, device=positions.device, dtype=torch.bool), 2)


@pytest.mark.parametrize('backend', ['warp', 'native'])
@pytest.mark.parametrize(('kernel', 'h'), [(k, 1.) for k in (*FACTORS, *SPLINES)] + [(K.Wendland2, 1 / 64)])
def test_density_value_position_products(device, backend, kernel, h):
    wp.init()
    ops = sph if backend == 'warp' else native
    dtype = sph.get_torch_precision()
    eps = torch.finfo(dtype).eps
    tie = torch.tensor(eps / 4, dtype=dtype)
    one = tie.new_tensor(1.)
    distances = torch.stack((
        tie.new_zeros(()), torch.nextafter(tie, tie.new_zeros(())), tie,
        torch.nextafter(tie, one), 8 * tie, tie.new_tensor(1 / 8),
        torch.nextafter(one, tie), one, torch.nextafter(one, tie.new_tensor(2.)),
    )) * h
    norm_floor = 1e-7 if dtype == torch.float32 else 1e-15
    exact = [
        float(_shape_derivative(kernel, Fraction(float(r) / h))) * min(1., float(r) / norm_floor)
        for r in distances
    ]
    profiles = FACTORS if kernel in FACTORS else SPLINES
    scale = float(profiles[kernel][0]) / (math.pi * h**3)
    positions = torch.stack((distances, torch.zeros_like(distances)), dim=1).to(device).requires_grad_()
    query, reference = _state(torch.zeros_like(positions), h), _state(positions, h)
    domain, adjacency = _domain(positions), _diagonal_adjacency(len(positions), device)
    properties = sph.OperationProperties(kernel, sph.WarpOperation.Density)

    def density(ref):
        return ops.warpOperation(query, properties, domain, adjacency=adjacency, referenceParticles=ref)

    direction = positions.new_tensor([1., 0.]).expand_as(positions).contiguous()
    cotangent = positions.new_tensor([1, -2, 3, -4, 5, -6, 7, -8, 9]) / 8
    (bar,) = torch.autograd.grad(density(reference), positions, cotangent)
    tangent = sph.ParticleTangentState(direction, None, None)
    jvp = ops.warpOperationJVP(query, properties, domain, adjacency=adjacency, referenceParticles=reference,
                               referenceTangentState=tangent)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(positions.detach(), direction)
        dual_jvp = forward_ad.unpack_dual(density(replace(reference, positions=dual))).tangent
    expected = positions.new_tensor(exact)
    expected_bar = expected * cotangent
    torch.testing.assert_close(bar[:, 1], torch.zeros_like(bar[:, 1]), rtol=0, atol=0)
    torch.testing.assert_close((bar * direction).sum(dim=1) / scale, cotangent * jvp / scale,
                               rtol=32 * eps, atol=32 * eps)
    for actual, target in ((bar[:, 0], expected_bar), (jvp, expected), (dual_jvp, expected)):
        # Near the center, spline derivative terms can cancel. Use C/h^3 to
        # scale their absolute error, and resolve the factored Wendland signal.
        torch.testing.assert_close(actual / scale, target, rtol=32 * eps, atol=32 * eps)
        if kernel in (K.Wendland2, K.Wendland4, K.Wendland6):
            torch.testing.assert_close(actual[1:5] / scale, target[1:5], rtol=64 * eps, atol=0)


@pytest.mark.parametrize('backend', ['warp', 'native'])
def test_density_exact_self_has_zero_spatial_adjoint(device, backend):
    wp.init()
    ops = sph if backend == 'warp' else native
    positions = torch.zeros((1, 2), device=device, dtype=sph.get_torch_precision(), requires_grad=True)
    # Spiky has a nonzero right radial slope, with a zero spatial norm pullback at self.
    properties = sph.OperationProperties(K.Spiky, sph.WarpOperation.Density)
    state = _state(positions, 1.)
    state.supports.requires_grad_()
    density = ops.warpOperation(state, properties, _domain(positions),
                                adjacency=_diagonal_adjacency(1, device))
    bar, support_bar = torch.autograd.grad(density, (positions, state.supports), torch.ones_like(density))
    torch.testing.assert_close(bar, torch.zeros_like(bar), rtol=0, atol=0)
    # The nonzero support derivative ensures the self pair actually contributes.
    rtol = 32 * torch.finfo(positions.dtype).eps
    torch.testing.assert_close(density, density.new_full((1,), 10 / math.pi), rtol=rtol, atol=0)
    torch.testing.assert_close(support_bar, support_bar.new_full((1,), -20 / math.pi), rtol=rtol, atol=0)
