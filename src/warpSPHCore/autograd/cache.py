from .._backend import BACKEND
if BACKEND == 'warp':
    import warp as wp
import torch
from ..type_config import *


# Reusable cache for tiny default tensors passed to kernels as optional dummy args.
# Keyed by tensor role + shape + dtype + device to avoid per-call allocations.
_DUMMY_TENSOR_CACHE: dict[tuple, torch.Tensor] = {}


def ownedBackwardSeed(grad: torch.Tensor) -> torch.Tensor:
    """Copy the cotangent to owned storage with canonical strides for Warp."""
    # Torch treats expanded singleton and empty tensors with zero strides as
    # contiguous. Request the layout explicitly when copying the seed.
    return grad.clone(memory_format=torch.contiguous_format)


def clearDummyTensorCache() -> None:
    """Clear all cached dummy tensors.

    Useful when explicitly reclaiming memory across long-lived sessions.
    """
    _DUMMY_TENSOR_CACHE.clear()


from ..profiling import record_function


def getCachedWarpArray(t: torch.Tensor, use_cache: bool = False) -> "wp.array":
    """Return a Warp view, optionally reusing the view attached to `t`.

    The default builds a fresh wrapper with independent gradient storage if
    requested. Reuse is keyed on the original tensor object through the Field
    registry. Distinct tensor objects can share a storage address. Reusing
    their wrappers by address would also share mutable Warp gradient buffers.

    Pass the original tensor, since `detach()` creates a new tensor object
    each time. Both conversion paths detach internally. The state-aware
    wrapper enables reuse on its no-grad path and by default on its grad
    path, where it zeroes the persistent Warp gradient buffer on acquisition
    (`WARPSPHCORE_FIELD_CACHE_GRAD=0` disables grad view reuse). The argument
    wrapper also reuses views for tensors carrying neither a forward dual
    tangent nor reverse gradients.
    """
    from ..util.cast import castTorchToWarpAsBuiltins
    from ..util.fieldRegistry import acquireView
    if use_cache:
        return acquireView(t)
    return castTorchToWarpAsBuiltins(t.detach().contiguous())


def clearWarpArrayCache() -> None:
    """Deprecated compatibility no-op for the removed global Warp array cache."""
    pass

def getCachedDummyTensor(
    shape,
    *,
    dtype: torch.dtype,
    device: torch.device,
    fillValue: float = 0.0,
) -> torch.Tensor:
    """Return a shared cached tensor for optional kernel arguments.

    This avoids allocating new placeholder tensors on every kernel launch.
    """
    normalized_shape = tuple(int(s) for s in shape)
    key = ("dummy", normalized_shape, str(dtype), str(device), float(fillValue))

    tensor = _DUMMY_TENSOR_CACHE.get(key)
    if tensor is None:
        tensor = torch.full(normalized_shape, fillValue, dtype=dtype, device=device).contiguous()
        _DUMMY_TENSOR_CACHE[key] = tensor

    return tensor


def getCachedIdentityMatrices(
    dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a shared cached tensor with shape (1, dim, dim) containing I."""
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")

    key = ("identity", int(dim), str(dtype), str(device))
    tensor = _DUMMY_TENSOR_CACHE.get(key)
    if tensor is None:
        tensor = torch.eye(dim, dtype=dtype, device=device).unsqueeze(0).contiguous()
        _DUMMY_TENSOR_CACHE[key] = tensor

    return tensor



def clearKernelArgsCache() -> None:
    """Deprecated compatibility no-op for the removed kernel-argument cache."""
    pass
