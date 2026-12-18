#!/usr/bin/env python3
"""Per-stage call-overhead benchmark for warpSPHCore operator calls.

Measures forward Density calls using a reused adjacency list. With
``--grad``, also measure the forward call that records an autograd graph.

Named stage columns are self CPU times from torch.profiler record_function
sections, in microseconds per call:
    extract   -- extractStateInfo (state resolution, dummy-tensor lookups)
    convert   -- StateAwareWarpFunction.forward's torch-to-Warp conversion
    build_fn  -- Warp struct assembly
    allocate  -- output allocation via launch_kernel

``total`` measures a synchronized batch with Core record_function hooks
enabled and no torch profiler attached. ``profiled_total`` measures a
separate batch including the profiler's setup and teardown. The named stages
come from that instrumented batch. The difference between the two totals
includes profiler overhead. Use each batch's timing independently.

Set WARPSPHCORE_PROFILING=1 before launching the benchmark so Core emits the
named sections. From the Core source checkout:

    export WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp WARPSPHCORE_PROFILING=1
    python scripts/benchmarks/bench_call_overhead.py --ns 2000 20000 200000 --dims 2
    python scripts/benchmarks/bench_call_overhead.py --grad --ns 20000

To keep a report, set WARPSPH_DEVELOPMENT_ROOT to the shared evidence root:

    study="$WARPSPH_DEVELOPMENT_ROOT/core/experiments/call-overhead"
    mkdir -p "$study"
    run="$(mktemp -d "$study/run.XXXXXXXX")"
    python scripts/benchmarks/bench_call_overhead.py --device cpu --ns 64 --iters 20 --record "$run/report.md"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

# --------------------------------------------------------------------------
# Lazy configuration, same idiom as operation_matrix.py: warpSPHCore bakes
# scalar_t into every @wp.kernel/@wp.func at first import, so precision must
# be set via warpSPHCore_PRECISION before any warpSPHCore submodule is
# touched, and every name below is populated by _configure().
# --------------------------------------------------------------------------
ParticleState = None
DomainDescription = None
OperationProperties = None
radiusSearchCompactHashMap = None
warpOperation = None
WarpOperation = None
KernelFunctions = None
SupportScheme = None
OperationDirection = None
generateNeighborTestData = None
n_h_to_nH = None


def _configure(precision: str) -> None:
    global ParticleState, DomainDescription, OperationProperties, radiusSearchCompactHashMap
    global warpOperation, WarpOperation, KernelFunctions, SupportScheme, OperationDirection
    global generateNeighborTestData, n_h_to_nH

    os.environ["warpSPHCore_PRECISION"] = precision

    import warp as wp
    wp.init()

    import warpSPHCore
    import warpSPHCore.util

    ParticleState = warpSPHCore.ParticleState
    DomainDescription = warpSPHCore.dataTypes.DomainDescription
    OperationProperties = warpSPHCore.OperationProperties
    radiusSearchCompactHashMap = warpSPHCore.radiusSearchCompactHashMap
    warpOperation = warpSPHCore.warpOperation
    WarpOperation = warpSPHCore.enumTypes.WarpOperation
    KernelFunctions = warpSPHCore.enumTypes.KernelFunctions
    SupportScheme = warpSPHCore.enumTypes.SupportScheme
    OperationDirection = warpSPHCore.enumTypes.OperationDirection
    generateNeighborTestData = warpSPHCore.util.generateNeighborTestData
    n_h_to_nH = warpSPHCore.n_h_to_nH


# --------------------------------------------------------------------------
# Scenario construction
# --------------------------------------------------------------------------

# Hard ceiling on actual particle count. generateNeighborTestData's first
# argument is particles-PER-AXIS, not a total count (total is roughly
# nx**dim) -- passing a total particle count straight through as nx has
# silently requested nx**dim particles before (e.g. N=20000 in 2D -> ~4e8
# particles -> tens of GB of VRAM and a hung system). This is a hard stop,
# not a warning: build_case must never allocate past this without the caller
# explicitly raising it.
_MAX_PARTICLES = 2_000_000


def build_case(n_target: int, dim: int, device: torch.device, dtype: torch.dtype,
                requires_grad: bool, n_h: float = 1.4):
    # Convert the desired total particle count into the per-axis count
    # generateNeighborTestData actually expects (total scales as nx**dim).
    nx = max(2, round(n_target ** (1.0 / dim)))
    estimated_total = nx ** dim
    if estimated_total > _MAX_PARTICLES:
        raise ValueError(
            f"build_case(n_target={n_target}, dim={dim}) would allocate an "
            f"estimated {estimated_total:,} particles (nx={nx} per axis), "
            f"over the {_MAX_PARTICLES:,} safety ceiling. Refusing."
        )
    target_neighbors = int(round(n_h_to_nH(n_h, dim)))
    positions, supports, _, domain, dx = generateNeighborTestData(
        nx, target_neighbors, dim, True, device
    )
    positions = positions.to(dtype=dtype)
    supports = supports.to(dtype=dtype)
    domain = DomainDescription(
        min=domain.min.to(dtype=dtype),
        max=domain.max.to(dtype=dtype),
        periodic=domain.periodic,
        dim=domain.dim,
    )
    masses = torch.full((positions.shape[0],), dx ** dim, device=device, dtype=dtype)
    kinds = torch.zeros(positions.shape[0], device=device, dtype=torch.int32)

    if requires_grad:
        positions = positions.detach().clone().requires_grad_(True)
        supports = supports.detach().clone().requires_grad_(True)
        masses = masses.detach().clone().requires_grad_(True)

    particles = ParticleState(
        positions=positions.contiguous(),
        supports=supports.contiguous(),
        masses=masses.contiguous(),
        densities=None,
        kinds=kinds.contiguous(),
    )
    return particles, domain


# --------------------------------------------------------------------------
# Profiler-based per-stage timing
# --------------------------------------------------------------------------

_STAGE_LABELS = {
    "extract":  "extractStateInfo [ESI]",
    "convert":  "SAWF.forward - convert",
    "build_fn": "SAWF.forward - build_fn",
    "allocate": "launch_kernel - allocate_output",
}


@dataclass
class StageTimes:
    total_us: float
    profiled_total_us: float
    stage_us: dict[str, float]
    n_calls: int

    def per_call(self) -> dict:
        return {
            **{name: us / self.n_calls for name, us in self.stage_us.items()},
            "total": self.total_us / self.n_calls,
            "profiled_total": self.profiled_total_us / self.n_calls,
        }


def _synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_bench(fn, device: torch.device, warmup: int, iters: int) -> StageTimes:
    for _ in range(warmup):
        fn()
    _synchronize(device)

    started = time.perf_counter()
    for _ in range(iters):
        fn()
    _synchronize(device)
    total_us = (time.perf_counter() - started) * 1e6

    from torch.profiler import profile, ProfilerActivity
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    t0 = time.perf_counter()
    with profile(activities=activities, record_shapes=False) as prof:
        for _ in range(iters):
            fn()
        _synchronize(device)
    t1 = time.perf_counter()

    stage_us = {name: 0.0 for name in _STAGE_LABELS}
    for evt in prof.key_averages():
        for name, label in _STAGE_LABELS.items():
            if evt.key == label:
                # self_cpu_time_total excludes time attributed to nested
                # record_function children, so nested stages don't double count.
                stage_us[name] += evt.self_cpu_time_total

    missing = [label for name, label in _STAGE_LABELS.items()
               if not isfinite(stage_us[name]) or stage_us[name] <= 0]
    if missing:
        raise RuntimeError("Missing positive profiler times for " + ", ".join(missing))

    return StageTimes(total_us=total_us, profiled_total_us=(t1 - t0) * 1e6,
                      stage_us=stage_us, n_calls=iters)


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------

def make_call(n: int, dim: int, grad: bool, device: torch.device, dtype: torch.dtype):
    particles, domain = build_case(n, dim, device, dtype, requires_grad=grad)
    actual_n = particles.positions.shape[0]
    adjacency = radiusSearchCompactHashMap(particles, domain, mode=SupportScheme.Gather)
    op_props = OperationProperties(
        kernel=KernelFunctions.Wendland2,
        operation=WarpOperation.Density,
        supportMode=SupportScheme.Gather,
        operationMode=OperationDirection.AllToAll,
    )

    def call():
        return warpOperation(particles, op_props, domain, adjacency=adjacency)

    return call, actual_n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ns", type=int, nargs="+", default=[2000, 20000, 200000])
    ap.add_argument("--dims", type=int, nargs="+", default=[2])
    ap.add_argument("--precision", choices=["float32", "float64"], default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--grad", action="store_true", help="also run the grad-path variant")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--record", type=Path, help="write results as a Markdown table at a new path")
    args = ap.parse_args()
    if args.warmup < 0 or args.iters < 1:
        ap.error("--warmup must be nonnegative and --iters must be positive")
    if os.environ.get("WARPSPHCORE_PROFILING") != "1":
        ap.error("set WARPSPHCORE_PROFILING=1 before launching the benchmark")
    if args.record is not None and (args.record.exists() or args.record.is_symlink()):
        ap.error(f"--record already exists: {args.record}")

    _configure(args.precision)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    dtype = torch.float32 if args.precision == "float32" else torch.float64

    timings = [*_STAGE_LABELS, "total", "profiled_total"]
    header = ["dim", "N", "grad", *timings]
    rows = []
    failed = False
    print(f"{'dim':>4} {'N':>8} {'grad':>5} "
          + " ".join(f"{name:>14}" for name in timings) + "   (us/call)")

    grad_variants = [False, True] if args.grad else [False]

    for dim in args.dims:
        for n in args.ns:
            for grad in grad_variants:
                try:
                    call, actual_n = make_call(n, dim, grad, device, dtype)
                    iters = args.iters if actual_n <= 20000 else max(20, args.iters // 10)
                    times = run_bench(call, device, args.warmup, iters)
                    per = times.per_call()
                    print(f"{dim:>4} {actual_n:>8} {str(grad):>5} "
                          + " ".join(f"{per[name]:14.2f}" for name in timings))
                    rows.append([dim, actual_n, grad, *[per[name] for name in timings]])
                except Exception as e:
                    failed = True
                    print(f"{dim:>4} {n:>8} {str(grad):>5}   ERROR: {e}",
                          file=sys.stderr)

    if failed:
        return 1
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("x", encoding="utf-8") as f:
            f.write("# Core operator call overhead\n\n")
            f.write(f"precision={args.precision} device={args.device}\n\n")
            f.write("Forward Density with a reused adjacency list.\n\n")
            f.write("Microseconds per call. Named stages are self CPU times from the "
                    "instrumented batch. Both batches enable Core record_function hooks. "
                    "The total batch has no torch profiler attached. The profiled_total "
                    "batch includes profiler setup and teardown.\n\n")
            f.write("| " + " | ".join(header) + " |\n")
            f.write("|" + "---|" * len(header) + "\n")
            for r in rows:
                f.write("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |\n")
        print(f"\nWrote {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
