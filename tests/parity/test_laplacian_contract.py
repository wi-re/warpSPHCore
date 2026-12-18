"""Laplacian values and first-order products versus the maintained Warp paths."""
from dataclasses import replace
import pytest
import torch
import warp as wp
import warpSPHCore as sph
from warpSPHCore.native.api import warpOperationJVP as native_jvp
from warpSPHCore.type_config import get_torch_precision
from warpSPHCore.coreOperations.native.wrapper import sphOperation
from _primal_reverse_parity import assert_parity, singular_radial_boundary
from _support.laplacian_contract import case


def compare(values,functions,tolerance,*,allow_nonfinite=False):
    actual=functions('native')(*values);expected=functions('warp')(*values)
    seed=torch.linspace(.2,.7,actual.numel(),device=actual.device,dtype=actual.dtype).reshape_as(actual)
    assert_parity(actual,expected,rtol=tolerance,atol=tolerance,allow_nonfinite=allow_nonfinite)
    got=torch.autograd.grad(actual,values,seed,allow_unused=True)
    want=torch.autograd.grad(expected,values,seed,allow_unused=True)
    for a,b,value in zip(got,want,values):
        assert_parity(torch.zeros_like(value) if a is None else a,
            torch.zeros_like(value) if b is None else b,rtol=tolerance,atol=tolerance,allow_nonfinite=allow_nonfinite)


@pytest.fixture(scope='module',autouse=True)
def initialize_reference():
    wp.init()


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('corrected',[False,True])
def test_all_kernel_variant_values_and_reverse(device,kernel,dimension,mode,corrected):
    dtype=get_torch_precision();index=list(sph.KernelFunctions).index(kernel)
    q,r,d,p,g,v,states,functions=case(device,dimension,dtype,kernel=kernel,mode=mode,
        field_shape=(dimension,),scheme=list(sph.GradientScheme)[index%4],
        support=list(sph.SupportScheme)[index%6],corrected=corrected)
    compare(v,functions,1e-3 if dtype==torch.float32 else 5e-8)


@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('corrected',[False,True])
@pytest.mark.parametrize('positive',[False,True])
@pytest.mark.parametrize('dimension',[1,2,3])
def test_packed_fields_positive_filter_and_dot_reverse(device,mode,corrected,positive,dimension):
    q,r,d,p,g,v,states,functions=case(device,dimension,get_torch_precision(),field_shape=(dimension,2,3),
        mode=mode,corrected=corrected,positive=positive)
    compare(v,functions,1e-3 if v[0].dtype==torch.float32 else 5e-8)
    if positive and v[0].dtype==torch.float64:
        assert torch.autograd.gradcheck(functions('warp'),v,fast_mode=True,atol=5e-5,rtol=8e-4)


@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('corrected',[False,True])
def test_independent_query_reference_field_axes(device,mode,corrected):
    q,r,d,p,g,v,states,functions=case(device,dtype=get_torch_precision(),field_shape=(2,3),corrected=corrected,mode=mode)
    v=list(v);v[10]=v[10].detach().reshape(3,3,2).requires_grad_();v=tuple(v)
    compare(v,functions,1e-3 if v[0].dtype==torch.float32 else 5e-8)


@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.Spiky,sph.KernelFunctions.ViscosityKernel])
def test_field_only_jvp_does_not_read_geometry_hessian(device,mode,kernel):
    q,r,d,p,g,v,states,functions=case(device,dtype=get_torch_precision(),field_shape=(2,),mode=mode,kernel=kernel)
    v=[x.detach() for x in v];v[0]=torch.full_like(v[0],1e-15);v[1]=torch.zeros_like(v[1]);q,r,d=states(v[:10])
    options=dict(referenceParticles=r,queryValues=v[14],referenceValues=v[10],adjacency=g,
        tangentQueryValues=torch.full_like(v[14],.03),tangentReferenceValues=torch.full_like(v[10],.07))
    actual=native_jvp(q,p,d,**options);expected=sph.warpOperationJVP(q,p,d,**options)
    tolerance=1e-3 if v[0].dtype==torch.float32 else 5e-8
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('direction',list(sph.OperationDirection))
def test_support_and_direction_contracts(device,mode,support,direction):
    q,r,d,p,g,v,states,functions=case(device,2,get_torch_precision(),field_shape=(2,),support=support,mode=mode)
    p=replace(p,operationMode=direction)
    compare(v,lambda backend:functions(backend,p),1e-3 if v[0].dtype==torch.float32 else 5e-8)


@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_corrected_explicit_jvp_products(device,kernel,mode):
    from warpSPHCore.coreOperations.wp_laplacianJVP import computeSPHLaplacianGeometryJVP
    from warpSPHCore.native.api import warpOperationJVP as native_jvp
    index=list(sph.KernelFunctions).index(kernel)
    q,r,d,p,g,v,states,functions=case(device,2,get_torch_precision(),kernel=kernel,mode=mode,field_shape=(2,),
        support=list(sph.SupportScheme)[index%6],scheme=list(sph.GradientScheme)[index%4])
    q,r,d=states(v[:10]);t=tuple(x.detach().cos()*.03 for x in v)
    options=dict(referenceParticles=r,referenceTangentState=sph.ParticleTangentState(t[1],t[3],t[4],t[9]),
        queryTangentState=sph.ParticleTangentState(t[0],t[2],None,t[8]),queryValues=v[14],referenceValues=v[10],
        tangentQueryValues=t[14],tangentReferenceValues=t[10],referenceVolumes=v[13],tangentReferenceVolumes=t[13])
    if mode!=sph.LaplacianScheme.Naive:
        options.update(crkState=sph.CRKState(v[11],v[12],v[15],v[16]),
            crkTangentState=sph.CRKTangentState(t[11],t[12],t[15],t[16]),
            renormalizationState=sph.RenormalizationState(v[18]),renormalizationTangentState=sph.RenormalizationTangentState(t[18]))
    expected=computeSPHLaplacianGeometryJVP(q,d,p.kernel,p.supportMode,g,laplacianMode=mode,
        gradientMode=p.gradientMode,operationMode=p.operationMode,**options)
    actual=native_jvp(q,p,d,adjacency=g,**options)
    tolerance=1e-3 if v[0].dtype==torch.float32 else 5e-8
    assert_parity(actual,expected,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',['self','tiny','clamped','epsilon','near','cutoff','interior'])
@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('mode',list(sph.LaplacianScheme))
def test_boundary_reverse_products(device,kernel,separation,dimension,mode):
    dtype=get_torch_precision();eps=1e-7 if dtype==torch.float32 else 1e-15
    delta={'self':0.,'tiny':eps*1e-5,'clamped':eps*.85,'epsilon':eps,'near':eps*10,'cutoff':.8,'interior':.56}[separation]
    q,r,d,p,g,v,states,functions=case(device,dimension,dtype,kernel=kernel,
        mode=mode,field_shape=(dimension,),support=sph.SupportScheme.PartialSymmetric)
    qx=v[0].new_zeros((2,dimension));qx[:,0]=delta;rx=torch.zeros_like(qx);h=qx.new_full((2,),.8)
    kinds=torch.zeros(2,device=device,dtype=torch.int32);mass=h.new_ones(2)
    q=sph.ParticleState(qx,h,mass,kinds,mass);r=replace(q,positions=rx,supports=h.clone())
    d=replace(d,periodic=torch.zeros(dimension,device=device,dtype=torch.bool))
    g=sph.AdjacencyList(None,torch.arange(2,device=device,dtype=sph.get_torch_index_dtype()),torch.ones(2,device=device,dtype=torch.int32),torch.arange(2,device=device,dtype=sph.get_torch_offset_dtype()),2,2)
    values=tuple(x.detach().clone().requires_grad_() for x in (qx,rx,h,h.clone(),mass,d.min,d.max))
    fi=h.new_tensor([.2,-.3])[:,None].repeat(1,dimension);fj=h.new_tensor([.9,.4])[:,None].repeat(1,dimension)
    def run(backend):
        return lambda a,b,c,e,m,lo,hi:sphOperation(replace(q,positions=a,supports=c),p,replace(d,min=lo,max=hi),fi,fj,
            referenceParticles=replace(r,positions=b,supports=e,masses=m),adjacency=g,backend=backend)
    allow_nonfinite=singular_radial_boundary(kernel,separation)
    # The taped Naive quotient and near-origin viscosity can overflow.
    near_origin=separation in ("tiny","clamped","epsilon","near")
    allow_nonfinite |= near_origin and (mode==sph.LaplacianScheme.Naive or kernel==sph.KernelFunctions.ViscosityKernel)
    compare(values,run,3e-3 if dtype==torch.float32 else 2e-7,allow_nonfinite=allow_nonfinite)
    from warpSPHCore.native._inputs import prepare_operator_inputs
    from warpSPHCore.native._build import build
    from warpSPHCore.native.api import warpOperationJVP as native_jvp
    from warpSPHCore.coreOperations.wp_laplacianJVP import computeSPHLaplacianGeometryJVP
    a,b,c,e,m,lo,hi=values;qi=replace(q,positions=a,supports=c);rj=replace(r,positions=b,supports=e,masses=m)
    packed=prepare_operator_inputs(qi,rj,replace(d,min=lo,max=hi),p,g,fields=(fi,fj,mass))
    slots=(0,1,2,3,4,7,8);native=run('native')(*values);seed=torch.full_like(native,.3)
    raw=build().laplacian_adjoint(packed,seed,sum(1<<s for s in slots),p.supportMode.value,p.operationMode.value,p.kernel.value,p.gradientMode.value,mode.value,False)
    owned=torch.autograd.grad(native,values,seed)
    tolerance=3e-3 if dtype==torch.float32 else 2e-7
    for slot,want in zip(slots,owned):assert_parity(raw[slot],want,rtol=tolerance,atol=tolerance,allow_nonfinite=allow_nonfinite)
    qt=sph.ParticleTangentState(a.detach().new_full(a.shape,.02),c.detach()*.03,None,None)
    rt=sph.ParticleTangentState(b.detach().new_full(b.shape,-.01),e.detach()*-.02,m.detach()*.04,None)
    qi=replace(qi,positions=a.detach(),supports=c.detach());rj=replace(rj,positions=b.detach(),supports=e.detach(),masses=m.detach())
    options=dict(queryTangentState=qt,referenceTangentState=rt,referenceParticles=rj,queryValues=fi,referenceValues=fj)
    actual=native_jvp(qi,p,d,adjacency=g,**options)
    reference=computeSPHLaplacianGeometryJVP(qi,d,kernel,p.supportMode,g,laplacianMode=mode,
        gradientMode=p.gradientMode,operationMode=p.operationMode,**options)
    assert_parity(actual,reference,rtol=tolerance,atol=tolerance,allow_nonfinite=allow_nonfinite)


def test_calibration_grid_and_first_order_scope(device,monkeypatch):
    from warpSPHCore.radiusSearch.compactHash.buildHashmap import buildCompactHashMap
    dtype=get_torch_precision();q,r,d,p,g,v,states,functions=case(device,dtype=dtype,corrected=True)
    p=replace(p,calibrateNormalization=True,n_h=2.57)
    grid=buildCompactHashMap(q.positions,r.positions,q.supports,r.supports,d.periodic,d,p.supportMode)
    run=lambda backend:functions(backend,p,grid)
    expected=run('warp')(*v);seed=torch.ones_like(expected)
    want=torch.autograd.grad(expected,v,seed,create_graph=True,allow_unused=True)
    assert all(z is None or not z.requires_grad for z in want)
    with pytest.raises(RuntimeError,match='setup_context|storage'):torch.func.vjp(lambda x:run('warp')(x,*v[1:]),v[0])
    monkeypatch.setattr(wp,'launch',lambda *a,**k:pytest.fail('native laplacian imported/launched Warp'))
    actual=run('native')(*v);got=torch.autograd.grad(actual,v,seed,allow_unused=True)
    tolerance=7e-4 if dtype==torch.float32 else 3e-8
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
    for a,b,x in zip(got,want,v):torch.testing.assert_close(torch.zeros_like(x) if a is None else a,torch.zeros_like(x) if b is None else b,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('separate_query_volume',[False,True])
def test_query_volume_fallback_and_unread_volume(device,separate_query_volume):
    q,r,d,p,g,v,states,functions=case(device,dtype=get_torch_precision())
    unread=v[13].new_ones(4).requires_grad_();values=(*v,unread)
    def function(backend):
        def run(*x):
            qi,rj,domain=states(x[:10])
            volume=x[-1] if separate_query_volume else x[13]
            return sphOperation(qi,p,domain,x[14],x[10],referenceParticles=rj,adjacency=g,
                queryVolumes=volume,referenceVolumes=x[13] if separate_query_volume else None,backend=backend)
        return run
    compare(values,function,7e-4 if v[0].dtype==torch.float32 else 3e-8)
    qi,rj,domain=states(v[:10]);tangent=v[13].detach()*.03
    # Warp routes correction-only products through its geometry dispatcher.
    options=dict(referenceParticles=rj,adjacency=g,referenceValues=v[10],
        queryTangentState=sph.ParticleTangentState(torch.zeros_like(qi.positions),None,None,None),
        queryValues=v[14],
        queryVolumes=unread if separate_query_volume else v[13],
        referenceVolumes=v[13] if separate_query_volume else None,
        tangentQueryVolumes=torch.ones_like(unread)*.07 if separate_query_volume else tangent,
        tangentReferenceVolumes=tangent if separate_query_volume else None)
    tolerance=7e-4 if v[0].dtype==torch.float32 else 3e-8
    actual=native_jvp(qi,p,domain,**options)
    # The reference JVP rejects query-volume roles; normalize their alias
    # to its supported reference-volume input for the numerical comparison.
    reference_options={key:value for key,value in options.items() if key not in ('queryVolumes','tangentQueryVolumes')}
    reference_options.update(referenceVolumes=v[13],tangentReferenceVolumes=tangent)
    expected=sph.warpOperationJVP(qi,p,domain,**reference_options)
    assert torch.count_nonzero(expected) and torch.count_nonzero(actual)
    assert_parity(actual,expected,rtol=tolerance,atol=tolerance)
    torch.testing.assert_close(actual,function('native')(*values)*.03,rtol=tolerance,atol=tolerance)
