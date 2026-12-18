"""Shared comparison for single-output primal and taped reverse parity."""

import torch


def compare_native_warp_reverse(values, functions, tolerance):
    actual = functions("native")(*values)
    expected = functions("warp")(*values)
    seed = actual.detach().cos().contiguous()
    torch.testing.assert_close(
        actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True,
    )
    actual_bars = torch.autograd.grad(actual, values, seed, allow_unused=True)
    expected_bars = torch.autograd.grad(expected, values, seed, allow_unused=True)
    for actual_bar, expected_bar, value in zip(actual_bars, expected_bars, values):
        torch.testing.assert_close(
            torch.zeros_like(value) if actual_bar is None else actual_bar,
            torch.zeros_like(value) if expected_bar is None else expected_bar,
            rtol=tolerance, atol=tolerance, equal_nan=True,
        )
