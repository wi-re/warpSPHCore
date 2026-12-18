"""Host-readback regression guards for the two sites Step H's sync census found.

See Core 74035f236057:docs/regression/real_workload_bottleneck_audit.md.

A device->host read (`.item()`, `bool(tensor)`, `.cpu()`, ...) drains the CUDA
queue, so one buried in a per-step code path costs real wall clock even though it
looks free. Both sites below were reading a value that either never changes for
the whole run (`domain.periodic`) or was only being consulted to *maybe* skip
work (`if torch.any(lowNbrMask)`), and between them they were 13.5 of the 39.1
readbacks a real solver step performed -- worth 1.08-1.20x of per-step wall clock
once removed, more than every caching layer in Steps A-F combined.

These tests fail if either is reintroduced. They assert on a *count*, not on
timing, so they are deterministic and cheap.
"""

import math
import traceback

import pytest
import torch

from warpSPHCore.radiusSearch.verlet.util import _minimum_image_delta


class _ReadbackCounter:
    """Counts device->host reads, optionally only those originating in `pathPart`.

    Patches the tensor methods that synchronize. `__bool__` matters as much as
    `.item()`: `if someTensor:` and `if torch.any(mask):` both route through it,
    and that pattern was the more common of the two in practice.
    """

    OPS = ("item", "__bool__", "tolist", "numpy")

    def __init__(self, pathPart=None):
        self.pathPart = pathPart
        self.hits = []
        self._originals = {}

    def __enter__(self):
        counter = self

        def makeWrapper(name, original):
            def wrapper(self, *args, **kwargs):
                if self.is_cuda:
                    stack = traceback.extract_stack()[:-1]
                    if counter.pathPart is None or any(counter.pathPart in f.filename for f in stack):
                        counter.hits.append((name, [f"{f.filename}:{f.lineno}" for f in stack[-4:]]))
                return original(self, *args, **kwargs)
            return wrapper

        for name in self.OPS:
            original = getattr(torch.Tensor, name)
            self._originals[name] = original
            setattr(torch.Tensor, name, makeWrapper(name, original))
        return self

    def __exit__(self, *exc):
        for name, original in self._originals.items():
            setattr(torch.Tensor, name, original)
        return False

    def report(self):
        return "\n".join(f"  {op}: {' < '.join(reversed(stack))}" for op, stack in self.hits)


requiresCuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                  reason="host-readback stalls only exist on a device")


@pytest.mark.gpu
@requiresCuda
def test_minimum_image_delta_does_not_read_back():
    """Was 11.5 readbacks per step -- the single largest source in a real step --
    from `bool(periodicity[d].item())` once per axis per call."""
    device = torch.device("cuda")
    current = torch.rand(256, 3, device=device)
    previous = torch.rand(256, 3, device=device)
    domainMin = torch.full((3,), -1.0, device=device)
    domainMax = torch.full((3,), 1.0, device=device)

    for periodic in ([True, True, True], [False, False, False], [True, False, True]):
        periodicity = torch.tensor(periodic, device=device)
        with _ReadbackCounter() as counter:
            _minimum_image_delta(current, previous, periodicity, domainMin, domainMax)
        assert not counter.hits, (
            f"_minimum_image_delta synchronized with periodic={periodic}:\n{counter.report()}"
        )


@pytest.mark.parametrize("periodic", [True, False])
def test_minimum_image_delta_measures_through_the_nearest_image(periodic):
    """The behaviour the branch was there for: a particle stepping across the seam
    has moved a little, not almost a whole box length -- but only when that axis is
    periodic. Pins the values, so a future rewrite cannot quietly drop the wrap."""
    domainMin = torch.tensor([-1.0])
    domainMax = torch.tensor([1.0])
    periodicity = torch.tensor([periodic])
    current = torch.tensor([[-0.95]])
    previous = torch.tensor([[0.95]])

    delta = _minimum_image_delta(current, previous, periodicity, domainMin, domainMax)
    expected = 0.1 if periodic else -1.9
    assert delta.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.gpu
@requiresCuda
def test_renormalization_does_not_read_back(particle_case):
    """Was 2 readbacks per step from `if torch.any(lowNbrMask):` guarding a masked
    assignment -- which is itself a synchronizing op, so the guard paid a stall to
    maybe avoid one."""
    from warpSPHCore import OperationProperties
    from warpSPHCore.enumTypes import (GradientScheme, KernelFunctions,
                                       OperationDirection, SupportScheme, WarpOperation)
    from warpSPHCore.renorm import computeRenormalizationMatrices

    particles = particle_case["particles"]
    if particles.positions.device.type != "cuda":
        pytest.skip("needs the CUDA parametrization of particle_case")

    properties = OperationProperties(
        kernel=KernelFunctions.Wendland2,
        operation=WarpOperation.Gradient,
        supportMode=SupportScheme.Gather,
        operationMode=OperationDirection.AllToAll,
        gradientMode=GradientScheme.Difference,
    )

    with _ReadbackCounter(pathPart="warpSPHCore/renorm.py") as counter:
        computeRenormalizationMatrices(particles, properties, particle_case["domain"],
                                       adjacency=particle_case["adjacency"])
    assert not counter.hits, f"renorm.py synchronized:\n{counter.report()}"


def test_low_neighbour_fallback_still_replaces_those_rows(device):
    import warpSPHCore as sph

    dtype = sph.get_torch_precision()
    query_positions = torch.tensor([[0., 0.], [2., 0.]], dtype=dtype, device=device)
    reference_positions = query_positions.new_tensor([
        [-.25, 0.], [.25, 0.], [0., .25], [0., 1.25],
        [1.75, 0.], [2.25, 0.], [2., .25], [2., -.25],
    ])
    queries = sph.ParticleState(
        positions=query_positions, supports=query_positions.new_ones(2),
        masses=query_positions.new_ones(2), densities=query_positions.new_ones(2),
        kinds=torch.zeros(2, dtype=torch.int32, device=device),
    )
    references = sph.ParticleState(
        positions=reference_positions, supports=reference_positions.new_ones(8),
        masses=reference_positions.new_tensor([1., 1., 1., 1., 1., 1., 1., 2.]),
        densities=reference_positions.new_ones(8),
        kinds=torch.zeros(8, dtype=torch.int32, device=device),
    )
    domain = sph.DomainDescription(
        min=query_positions.new_full((2,), -1.), max=query_positions.new_full((2,), 3.),
        periodic=torch.zeros(2, dtype=torch.bool, device=device), dim=2,
    )
    props = sph.OperationProperties(
        kernel=sph.KernelFunctions.Wendland2, supportMode=sph.SupportScheme.Gather,
        operation=sph.WarpOperation.Gradient, operationMode=sph.OperationDirection.AllToAll,
    )

    # Each CSR row has four candidates. Only the first row loses a candidate
    # outside support, so the public fallback must use the active count.
    adjacency = sph.AdjacencyList(
        paddedI=None,
        paddedJ=torch.arange(8, dtype=sph.get_torch_index_dtype(), device=device),
        numNeighbors=torch.full((2,), 4, dtype=torch.int32, device=device),
        edgeOffsets=torch.tensor([0, 4], dtype=sph.get_torch_offset_dtype(), device=device),
        numRows=2, numCols=8, numEdges=8,
    )
    query_tangent = sph.ParticleTangentState(torch.zeros_like(query_positions), None, None)
    reference_tangent = sph.ParticleTangentState(
        positions=None, supports=None,
        masses=reference_positions.new_tensor([1., 1., 1., 0., 1., 0., 0., 2.]),
    )
    C, _, state, tangent = sph.computeRenormalizationMatricesJVP(
        queries, props, domain, query_tangent, referenceTangentState=reference_tangent,
        referenceParticles=references, adjacency=adjacency,
    )
    L = state.renormalizationMatrices
    dL = tangent.renormalizationMatrices

    # At r=1/4 and h=1, a unit mass contributes a=(7/pi)*20*r^2*(1-r)^3
    # along its axis. The sparse raw covariance and tangent are both a*diag(2,1).
    # The healthy row has C=a*diag(2,3), dC=a*diag(1,2), and dL=-L*dC*L.
    a = (7. / math.pi) * 20. * .25**2 * .75**3
    identity = torch.eye(2, dtype=dtype, device=device)
    torch.testing.assert_close(C[0], identity, rtol=0, atol=0)
    torch.testing.assert_close(L[0], identity, rtol=0, atol=0)
    torch.testing.assert_close(dL[0], torch.zeros_like(identity), rtol=0, atol=0)
    # Four short FP accumulations and a well-conditioned diagonal inverse.
    tolerances = {"rtol": 32 * torch.finfo(dtype).eps, "atol": 0}
    torch.testing.assert_close(C[1], torch.diag(query_positions.new_tensor([2 * a, 3 * a])),
                               **tolerances)
    torch.testing.assert_close(L[1], torch.diag(query_positions.new_tensor([1 / (2 * a), 1 / (3 * a)])),
                               **tolerances)
    torch.testing.assert_close(dL[1], torch.diag(query_positions.new_tensor([-1 / (4 * a), -2 / (9 * a)])),
                               **tolerances)


def test_verlet_motion_keeps_local_ulp_displacement():
    a=torch.tensor([[.25]],dtype=torch.float32)
    b=torch.nextafter(a,torch.full_like(a,float('inf')))
    actual=_minimum_image_delta(b,a,torch.tensor([True]),a.new_tensor([-.5]),a.new_tensor([.5]))
    assert torch.equal(actual,b-a)
