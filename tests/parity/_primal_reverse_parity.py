"""Shared comparison for single-output primal and taped reverse parity."""

import torch
from warpSPHCore.enumTypes import KernelFunctions


def singular_radial_boundary(kernel, separation):
    return ((kernel is KernelFunctions.ViscosityKernel and separation == "self") or
            (kernel is KernelFunctions.AdhesionKernel and separation == "cutoff"))


def assert_parity(actual, expected, *, allow_nonfinite=False, **kwargs):
    """Compare finite fixtures by default, with explicit exceptional-value parity."""
    torch.testing.assert_close(actual, expected, equal_nan=allow_nonfinite, **kwargs)
    if not allow_nonfinite:
        assert expected.isfinite().all(), "parity fixture must have a finite reference"


def compare_native_warp_reverse(values, functions, tolerance, *, allow_nonfinite=False):
    actual = functions("native")(*values)
    expected = functions("warp")(*values)
    seed = actual.detach().cos().contiguous()
    assert_parity(
        actual, expected, rtol=tolerance, atol=tolerance, allow_nonfinite=allow_nonfinite,
    )
    actual_bars = torch.autograd.grad(actual, values, seed, allow_unused=True)
    expected_bars = torch.autograd.grad(expected, values, seed, allow_unused=True)
    for actual_bar, expected_bar, value in zip(actual_bars, expected_bars, values):
        assert_parity(
            torch.zeros_like(value) if actual_bar is None else actual_bar,
            torch.zeros_like(value) if expected_bar is None else expected_bar,
            rtol=tolerance, atol=tolerance, allow_nonfinite=allow_nonfinite,
        )
