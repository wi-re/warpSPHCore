"""CRK factor-pipeline fixtures and independent moment references."""
import math

import torch
import warpSPHCore as sph


def check_coordinate_scale_and_products(device):
    dtype = sph.get_torch_precision()
    xy = torch.tensor([[-.375, -.25], [-.25, .125], [-.125, .375], [.125, -.375],
                       [.25, .25], [.375, -.125]], dtype=dtype, device=device)
    h = xy.new_full((len(xy),), 1.25)
    direction = xy.new_tensor([[1., 0.], [-.5, .25], [0., 1.], [.25, -.5], [-1., 0.], [.5, -.25]]) / 16
    n = len(xy)
    indices = torch.arange(n, device=device)
    graph = sph.AdjacencyList(None, indices.to(sph.get_torch_index_dtype()).repeat(n),
        torch.full((n,), n, device=device, dtype=torch.int32),
        indices.to(sph.get_torch_offset_dtype()) * n, n, n, numEdges=n*n)
    kernel = sph.KernelFunctions.Wendland2
    properties = sph.OperationProperties(kernel, operation=sph.WarpOperation.Interpolate,
                                         supportMode=sph.SupportScheme.Scatter)

    def dense_coefficients(positions):
        # Independently solve all constant/linear constraints together.
        # The dense reference uses the analytic compact Wendland2 shape.
        delta = positions[:, None] - positions[None, :]
        q = delta.norm(dim=-1) / 1.25
        w = (7 / math.pi) / 1.25**2 * (1 - q).clamp_min(0)**4 * (1 + 4*q)
        basis = torch.cat((torch.ones_like(w[..., None]), delta), dim=-1)
        moment = torch.einsum('ij,ija,ijb->iab', w / w.sum(1), basis, basis)
        rhs = moment.new_tensor([1., 0., 0.]).expand(n, 3)
        coefficient = torch.linalg.solve(moment, rhs.unsqueeze(-1)).squeeze(-1)
        return torch.cat((coefficient[:, :1], coefficient[:, 1:] / coefficient[:, :1]), dim=1)

    xy_ref = xy.double().requires_grad_()
    expected, d_expected = torch.autograd.functional.jvp(
        dense_coefficients, xy_ref, direction.double())
    seeds = torch.linspace(-.4, .8, 3*n, device=device, dtype=dtype).reshape(n, 3)
    expected_bar, = torch.autograd.grad(dense_coefficients(xy_ref), xy_ref, seeds.double())
    assert d_expected.abs().amax() > .01
    assert expected_bar.abs().amax() > .01

    tol = 2e-5 if dtype == torch.float32 else 4e-12
    kinds = torch.zeros(n, device=device, dtype=torch.int32)
    for scale in (1., 2.**-12):
        # Scale positions, support and masses together. Convert the pullback
        # from physical lengths to the reference coordinate units below.
        positions = (xy * scale).requires_grad_()
        p = sph.ParticleState(positions, h * scale, torch.full_like(h, scale**2),
                              kinds, torch.ones_like(h))
        domain = sph.DomainDescription(xy.new_full((2,), -scale), xy.new_full((2,), scale),
                                       torch.zeros(2, device=device, dtype=torch.bool), 2)
        volume, _, correction = sph.computeCRKFactors(p, domain, kernel, adjacency=graph)
        actual = torch.cat((correction.A[:, None], correction.B * scale), dim=1)
        torch.testing.assert_close(actual.double(), expected, rtol=tol, atol=tol)
        actual_bar, = torch.autograd.grad(actual, positions, seeds)
        torch.testing.assert_close(actual_bar.double() * scale, expected_bar, rtol=tol, atol=tol)

        tangent = sph.ParticleTangentState(direction * scale, None, None)
        _, _, _, product = sph.computeCRKFactorsJVP(
            p, domain, kernel, tangent, adjacency=graph, referenceTangentState=tangent)
        actual_product = torch.cat((product.A[:, None], product.B * scale), dim=1)
        torch.testing.assert_close(actual_product.double(), d_expected, rtol=tol, atol=tol)

        for field in (torch.ones_like(h), 1 + xy @ xy.new_tensor([1., 2.])):
            interpolated = sph.warpOperation(p, properties, domain, referenceValues=field,
                referenceVolumes=volume, adjacency=graph, crkState=correction)
            torch.testing.assert_close(interpolated, field, rtol=tol, atol=tol)


def case(device, dimension=2, dtype=torch.float64, kernel=None, *, consistency=False):
    # Every fluid reference estimates its volume against the boundary anchor.
    # This excludes self-pair singularities without modifying a kernel or its
    # reference formula. The moment cloud remains full rank in 1D-3D, including
    # adhesion's annular support, and exercises the active coefficient solve.
    eye = torch.eye(dimension, device=device, dtype=dtype) * .7
    rx = torch.cat((eye, -eye, torch.zeros((1, dimension), device=device, dtype=dtype)))
    qx = torch.tensor([[.015, -.01, .005], [-.01, .005, -.015]], device=device, dtype=dtype)[:, :dimension].clone()
    qx[:, 0] += 8; rx[:, 0] -= 4
    qh = torch.full((2,), 1.1, device=device, dtype=dtype)
    rh = torch.full((len(rx),), 1.3, device=device, dtype=dtype)
    values = tuple(x.detach().requires_grad_() for x in
        (qx, rx, qh, rh, qx.cos()*.03, rx.cos()*.02, qh.cos()*.03, rh.cos()*.02))
    qkind = torch.ones(2, device=device, dtype=torch.int32)
    rkind = torch.ones(len(rx), device=device, dtype=torch.int32); rkind[-1] = 0
    domain = sph.DomainDescription(qx.new_full((dimension,), -2), qx.new_full((dimension,), 2),
        torch.tensor([True] + [False]*(dimension-1), device=device), dimension)
    graph = sph.AdjacencyList(None, torch.arange(len(rx), device=device, dtype=sph.get_torch_index_dtype()).repeat(2),
        torch.full((2,), len(rx), device=device, dtype=torch.int32),
        torch.arange(2, device=device, dtype=sph.get_torch_offset_dtype())*len(rx), 2, len(rx))
    reference_graph = sph.AdjacencyList(None,
        torch.arange(len(rx), device=device, dtype=sph.get_torch_index_dtype()).repeat(len(rx)),
        torch.full((len(rx),), len(rx), device=device, dtype=torch.int32),
        torch.arange(len(rx), device=device, dtype=sph.get_torch_offset_dtype())*len(rx), len(rx), len(rx))
    kernel = kernel or sph.KernelFunctions.Wendland2

    def functions(backend):
        def run(*x):
            q = sph.ParticleState(x[0], x[2], torch.ones_like(x[2]), qkind, torch.ones_like(x[2]))
            r = sph.ParticleState(x[1], x[3], torch.ones_like(x[3]), rkind, torch.ones_like(x[3]))
            qt, rt = sph.ParticleTangentState(x[4], x[6], None), sph.ParticleTangentState(x[5], x[7], None)
            if consistency:
                if backend == 'native':
                    from warpSPHCore.crk.native.nt_factors import prepareCRK
                    prepared=prepareCRK(q,domain,kernel,sph.OperationDirection.TrueAllToToAll,graph,r,
                        referenceVolumeMode=sph.OperationDirection.FluidToBoundary,referenceAdjacency=reference_graph)
                    area,density,state=prepared.queryVolumes,prepared.consistencyDensity,prepared.crkState
                else:
                    from warpSPHCore.crk.crk_wrapper import computeCRKFactors
                    area,density,state=computeCRKFactors(q,domain,kernel,sph.OperationDirection.TrueAllToToAll,graph,r,
                        referenceVolumeMode=sph.OperationDirection.FluidToBoundary)
                return area,density,state.A,state.B,state.gradA,state.gradB
            if backend == 'native':
                from warpSPHCore.crk.native.nt_jvp import computeCRKFactorsJVP as compute
            else:
                from warpSPHCore.crk.crk_wrapper import computeCRKFactorsJVP as compute
            area, darea, primal, product = compute(q, domain, kernel, qt,
                operationMode=sph.OperationDirection.TrueAllToToAll, adjacency=graph,
                referenceState=r, referenceTangentState=rt,
                referenceVolumeMode=sph.OperationDirection.FluidToBoundary,
                **({'referenceAdjacency': reference_graph} if backend == 'native' else {}))
            return area, darea, primal.A, primal.B, primal.gradA, primal.gradB, product.A, product.B, product.gradA, product.gradB
        return run
    return values, functions
