"""Scalar options for ideal-gas MFM and MFV rates."""

import math
from numbers import Real
import operator
import struct

import torch


_SCALAR_FORMATS = {torch.float16: '=e', torch.float32: '=f'}


def checkedGamma(gamma, dtype: torch.dtype) -> float:
    if not isinstance(gamma, Real):
        raise TypeError('gamma must be a real host scalar')
    scalar_format = _SCALAR_FORMATS.get(dtype)
    message = 'gamma must be finite and greater than 1 in the rate precision'
    try:
        value = float(gamma)
        effective = value
        if scalar_format is not None:
            effective, = struct.unpack(scalar_format, struct.pack(scalar_format, value))
    except OverflowError as error:
        raise ValueError(message) from error
    if not 1.0 < effective < math.inf:
        raise ValueError(message)
    return value


def checkedOrder(order) -> int:
    if isinstance(order, (bool, torch.Tensor)):
        raise TypeError('order must be an integer')
    try:
        order = operator.index(order)
    except TypeError as error:
        raise TypeError('order must be an integer') from error
    if order not in (1, 2):
        raise ValueError('order must be 1 or 2')
    return order


def checkReferenceGamma(gamma: torch.Tensor) -> None:
    if gamma.numel() != 1 or gamma.ndim > 1:
        raise ValueError('gamma must be a scalar tensor for the Torch reference')
    if gamma.is_complex() or gamma.dtype == torch.bool:
        raise TypeError('gamma must be real')
    if gamma.device.type == 'cpu' and not bool(torch.isfinite(gamma) & (gamma > 1.0)):
        raise ValueError('gamma must be finite and greater than 1')
