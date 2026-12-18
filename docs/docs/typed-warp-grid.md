# Typed Warp fixed-slot grid

In a Warp process, `makeHashMapSlots`, `buildFixed` and `GraphedBuild` support
device-resident grid parameters for 2D and 3D. Pass a Warp scalar `radius`
array of shape `(1,)` and typed bounds and periodic-axis flags. The radius
array selects FP32 or FP64 for these slots. The host/Torch-input builder
uses separate storage and host numerical preparation.

```python
import warp as wp
from warpSPHCore.dataTypes import DomainDescription
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots, buildFixed

# low/high: same-type scalar (2,) device arrays; periodic: bool (2,).
# radius: positive scalar (1,), float32 or float64, on the same device.
domain = DomainDescription(low, high, periodic, 2)
slots = makeHashMapSlots(count, domain, radius, device=radius.device)
# positions: same-type (count, 2); supports: same-type (count,).
grid = slots.update_device(positions, supports)
# Or write into slots.positions/supports, then call buildFixed(slots).
slots.check()                 # explicit synchronizing diagnostic
```

Domain/radius are owned same-type snapshots. Cell width and integer cell counts
are calculated on the selected device using the retained finite Core grid
formula. Geometry/search quantities remain FP32 or FP64; integer sort keys,
counts and scans never share floating storage. Physical lengths keep the same
units: bounds, radius, supports and cell width all have units of length.
After populating the particle slots, call
`slots.update_domain_device(low, high, periodic, radius)` to replace these
snapshots and rebuild in the same buffers. Changes to dimension, dtype,
device, particle count or hash capacity require new slots.

Rebuilds retain particle sorting, occupied-cell compaction and hash sorting
scratch. GPU uses stable parallel merge ranking; CPU uses eight byte-radix passes
inside a Warp CPU kernel. No NumPy, Torch numerical operation, hidden readback,
CUB allocation cache or synchronization is used in construction/rebuilds.
Constructor allocations are explicit and bounded by a 1 GiB workspace guard;
warmed updates allocate nothing. `slots.array_bytes` includes owned scratch.
The graph wrapper uses Warp capture for these slots without a Torch sync.

The output preserves the existing compact hash layout, sorted original particle
IDs and stable within-cell order. `grid.hCell` is a **device array** in this
specialization; `slots.radius`, `grid.numCells` and `grid.status` stay on device.
Consumers must accept device-valued `hCell` and check `grid.status` before
using the index. Use host/Torch-input slots for particle consumers with a
host `hCell` contract, such as warpSPH's adaptive support-grid builder.

The [historical FluxBridge periodic-channel validation](https://github.com/wi-re/curvatureBoundaries/blob/65997112b03a25d55d682ccf98a55639b529c810/src/warpSPHBoundaries/validation/periodic_channel.py)
used this producer. Current FluxBridge element adjacency builds its own
bounds tree and uses Core's shared CSR utilities.

These slots use Warp execution. Per-axis cell counts must fit
2^24 for FP32 or int32 maximum for FP64; linear cell keys use int64.
Invalid domains, nonfinite positions/supports, nonpositive supports, or supports
above the declared radius set device failure status and `fits=False`.
A valid particle rebuild clears particle failures. A parameter failure persists
until valid snapshots are installed with `update_domain_device`. Explicit
`check()` synchronizes and raises on either failure.

Producer writes and consumer reads must use an ordered stream or explicit event
dependency. Each concurrent stream/snapshot needs its own mutable slots. Pointer
reuse does not establish content validity; rebuild after changing particles.

`tests/warp/radiusSearch/test_typedSlots.py` covers both precisions, 2D periodic
seams, status recovery and CUDA replay. A separate 3D mixed-periodic control
exercised changing the domain and radius, invalid-bound recovery, and replay
with the same buffer addresses in both precisions.
